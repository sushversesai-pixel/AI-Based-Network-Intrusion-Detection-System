import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  HardDrive,
  KeyRound,
  Loader2,
  Lock,
  Pencil,
  Play,
  Plus,
  Radio,
  RefreshCw,
  RotateCcw,
  Save,
  Server,
  Shield,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  UserCog,
  UserPlus,
  Users,
} from "lucide-react";
import { api, errorMessage } from "../lib/api";
import { useApi } from "../lib/hooks";
import { asArray, asRecord, fmtBytes, fmtDateTime, fmtNum, severityTone, timeAgo, titleCase } from "../lib/format";
import { useAuth, type PasswordPolicy } from "../context/AuthContext";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { useToast } from "../context/ToastContext";
import {
  BoolChip,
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
  StatCard,
  Tabs,
  Toggle,
} from "../components/ui";

const TABS = ["scoring", "rules", "capture", "retention", "users", "health", "profile"] as const;
type SettingsTab = (typeof TABS)[number];

const RISK_WEIGHT_KEYS = ["supervised", "anomaly", "rules", "repetition"] as const;
const SEVERITY_KEYS = ["low", "medium", "high", "critical"] as const;
const RETENTION_KEYS = [
  { key: "flows", label: "Network flows", hint: "Scored flows in Traffic Monitor" },
  { key: "alerts", label: "Alerts", hint: "Alerts whose last activity is older than this" },
  { key: "audit_logs", label: "Audit logs", hint: "System Logs audit trail entries" },
  { key: "simulations", label: "Simulation runs", hint: "Saved synthetic simulation history" },
  { key: "reports", label: "Reports", hint: "Generated report rows and files under reports/" },
] as const;

const RISK_WEIGHT_HINTS: Record<string, string> = {
  supervised: "Model probability that a flow is malicious. Skipped when no model is active.",
  anomaly: "Isolation Forest deviation from learned benign behaviour.",
  rules: "Strongest enabled defensive rule that fired for the flow.",
  repetition: "Repeated suspicious activity from the same source in the repetition window.",
};

const SCENARIO_OPTIONS: Array<{ key: string; label: string; continuous: boolean }> = [
  { key: "normal_browsing", label: "Normal web browsing", continuous: true },
  { key: "normal_dns", label: "Normal DNS activity", continuous: true },
  { key: "normal_file_transfer", label: "Normal file transfer", continuous: true },
  { key: "dos_like", label: "DoS-like traffic", continuous: true },
  { key: "ddos_like", label: "DDoS-like traffic", continuous: true },
  { key: "port_scan_like", label: "Port-scan-like patterns", continuous: true },
  { key: "brute_force_like", label: "Brute-force-like patterns", continuous: true },
  { key: "syn_flood_like", label: "SYN-flood-like patterns", continuous: true },
  { key: "suspicious_periodic", label: "Suspicious periodic communication", continuous: true },
  { key: "unusual_outbound_volume", label: "Unusual outbound data volume", continuous: true },
  { key: "unknown_anomaly", label: "Unknown anomalous behavior", continuous: true },
  { key: "mixed", label: "Mixed benign and suspicious", continuous: true },
  { key: "guided_demo", label: "Guided demo (bounded runs only)", continuous: false },
];

// Client-side mirror of backend rule parameter bounds: [min, max, integer].
const PARAM_BOUNDS: Record<string, [number, number, boolean]> = {
  min_connections: [1, 100000, true],
  min_distinct_ports: [2, 65535, true],
  min_bytes_per_second: [1000, 1e10, false],
  min_total_bytes: [1000, 1e11, false],
  min_syn_packets: [1, 100000, true],
  min_syn_ack_ratio: [1.0, 1000.0, false],
  min_incomplete_ratio: [0.01, 1.0, false],
  min_window_outbound_bytes: [1000, 1e12, false],
  min_single_flow_bytes: [1000, 1e10, false],
  max_inbound_outbound_ratio: [0.0, 1.0, false],
  max_interval_cv: [0.0, 5.0, false],
  min_distinct_destinations: [2, 100000, true],
};
const PER_FLOW_RULES = new Set(["abnormal_volume", "syn_ack_imbalance"]);

function fmtUptime(seconds: unknown): string {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (d > 0) return `${d}d ${h}h ${m}m`;
  if (h > 0) return `${h}h ${m}m ${sec}s`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

function parseNum(raw: string): number | null {
  if (raw.trim() === "") return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function passwordIssue(pw: string, policy: PasswordPolicy): string | null {
  if (pw.length < policy.min_length) return `Password must be at least ${policy.min_length} characters long.`;
  if (!/[a-z]/.test(pw)) return "Password must contain at least one lowercase letter.";
  if (!/[A-Z]/.test(pw)) return "Password must contain at least one uppercase letter.";
  if (!/[0-9]/.test(pw)) return "Password must contain at least one digit.";
  if (new TextEncoder().encode(pw).length > 72) return "Password must be at most 72 bytes long.";
  return null;
}

function WeightSumBadge({ total }: { total: number }) {
  const ok = Math.abs(total - 1) < 0.0001;
  return (
    <Chip tone={ok ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300" : "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"}>
      Sum: {fmtNum(total, 2)}
      {ok ? " · normalised" : total > 0 ? " · will be renormalised at scoring time" : " · must be greater than zero"}
    </Chip>
  );
}

// ===========================================================================
// Scoring & alerting
// ===========================================================================
interface ScoringForm {
  rw: Record<string, string>;
  sev: Record<string, string>;
  alert_min_risk: string;
  alert_dedup_window_seconds: string;
  anomaly_score_threshold: string;
  repetition_window_seconds: string;
  asset_criticality_bonus: string;
  critical_assets_text: string;
  sim_scenario: string;
  sim_records: string;
  sim_duration_seconds: string;
  sim_rate_per_second: string;
  sim_seed: string;
  sim_benign_ratio: string;
  mon_scenario: string;
  mon_rate_per_second: string;
  mon_duration_seconds: string;
}

function scoringFormFrom(values: Record<string, any>): ScoringForm {
  const rw = asRecord(values.risk_weights);
  const sev = asRecord(values.severity_thresholds);
  const sim = asRecord(values.simulation_defaults);
  const mon = asRecord(values.monitoring_defaults);
  const out: ScoringForm = {
    rw: {},
    sev: {},
    alert_min_risk: String(values.alert_min_risk ?? 40),
    alert_dedup_window_seconds: String(values.alert_dedup_window_seconds ?? 300),
    anomaly_score_threshold: String(values.anomaly_score_threshold ?? 0.95),
    repetition_window_seconds: String(values.repetition_window_seconds ?? 300),
    asset_criticality_bonus: String(values.asset_criticality_bonus ?? 10),
    critical_assets_text: asArray<string>(values.critical_assets).join("\n"),
    sim_scenario: String(sim.scenario ?? "mixed"),
    sim_records: String(sim.records ?? 600),
    sim_duration_seconds: String(sim.duration_seconds ?? 120),
    sim_rate_per_second: String(sim.rate_per_second ?? 5),
    sim_seed: String(sim.seed ?? 42),
    sim_benign_ratio: String(sim.benign_ratio ?? 0.6),
    mon_scenario: String(mon.scenario ?? "mixed"),
    mon_rate_per_second: String(mon.rate_per_second ?? 3),
    mon_duration_seconds: String(mon.duration_seconds ?? 0),
  };
  RISK_WEIGHT_KEYS.forEach((k) => {
    out.rw[k] = String(rw[k] ?? 0);
  });
  SEVERITY_KEYS.forEach((k) => {
    out.sev[k] = String(sev[k] ?? 0);
  });
  return out;
}

function ScoringSection() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sse = useSseVersion(["settings"]);
  const settingsApi = useApi((signal) => api("/settings", { signal }), [sse], { intervalMs: 60000 });
  const data = settingsApi.data;
  const patchable = asRecord(data?.patchable);
  const defaults = asRecord(data?.defaults);
  const notes = asRecord(data?.notes);
  const runtime = asRecord(data?.runtime);

  const [form, setForm] = useState<ScoringForm | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const sig = useMemo(
    () =>
      JSON.stringify({
        risk_weights: patchable.risk_weights,
        severity_thresholds: patchable.severity_thresholds,
        alert_min_risk: patchable.alert_min_risk,
        alert_dedup_window_seconds: patchable.alert_dedup_window_seconds,
        anomaly_score_threshold: patchable.anomaly_score_threshold,
        repetition_window_seconds: patchable.repetition_window_seconds,
        asset_criticality_bonus: patchable.asset_criticality_bonus,
        critical_assets: patchable.critical_assets,
        simulation_defaults: patchable.simulation_defaults,
        monitoring_defaults: patchable.monitoring_defaults,
      }),
    [patchable.risk_weights, patchable.severity_thresholds, patchable.alert_min_risk, patchable.alert_dedup_window_seconds, patchable.anomaly_score_threshold, patchable.repetition_window_seconds, patchable.asset_criticality_bonus, patchable.critical_assets, patchable.simulation_defaults, patchable.monitoring_defaults],
  );

  useEffect(() => {
    if (data) setForm(scoringFormFrom(patchable));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig]);

  const weightTotal = form ? RISK_WEIGHT_KEYS.reduce((acc, k) => acc + (parseNum(form.rw[k] ?? "") ?? 0), 0) : 0;

  const unsavedCount = useMemo(() => {
    if (!form) return 0;
    const base = scoringFormFrom(patchable);
    return JSON.stringify(form) === JSON.stringify(base) ? 0 : 1;
  }, [form, patchable]);

  function buildPatch(f: ScoringForm): { patch: Record<string, any> } | { error: string } {
    const patch: Record<string, any> = {};

    // Risk weights
    const rwNum: Record<string, number> = {};
    for (const k of RISK_WEIGHT_KEYS) {
      const v = parseNum(f.rw[k] ?? "");
      if (v === null) return { error: `Risk weight “${k}” must be a number.` };
      if (v < 0 || v > 1) return { error: `Risk weight “${k}” must be between 0 and 1.` };
      rwNum[k] = v;
    }
    const total = RISK_WEIGHT_KEYS.reduce((a, k) => a + rwNum[k], 0);
    if (total <= 0) return { error: "At least one risk weight must be greater than zero." };
    if (total > 1.5) return { error: "Risk weights should sum to about 1.0 (the backend allows a maximum total of 1.5)." };
    const baseRw = asRecord(patchable.risk_weights);
    if (RISK_WEIGHT_KEYS.some((k) => Number(rwNum[k]) !== Number(baseRw[k] ?? 0))) patch.risk_weights = rwNum;

    // Severity thresholds
    const sevNum: Record<string, number> = {};
    for (const k of SEVERITY_KEYS) {
      const v = parseNum(f.sev[k] ?? "");
      if (v === null) return { error: `Severity threshold “${k}” must be a number.` };
      if (v < 1 || v > 100) return { error: `Severity threshold “${k}” must be between 1 and 100.` };
      sevNum[k] = v;
    }
    if (!(0 < sevNum.low && sevNum.low < sevNum.medium && sevNum.medium < sevNum.high && sevNum.high < sevNum.critical && sevNum.critical <= 100)) {
      return { error: "Severity thresholds must satisfy 0 < low < medium < high < critical ≤ 100." };
    }
    const baseSev = asRecord(patchable.severity_thresholds);
    if (SEVERITY_KEYS.some((k) => Number(sevNum[k]) !== Number(baseSev[k] ?? 0))) patch.severity_thresholds = sevNum;

    const numeric: Array<{ key: "alert_min_risk" | "alert_dedup_window_seconds" | "anomaly_score_threshold" | "repetition_window_seconds" | "asset_criticality_bonus"; label: string; lo: number; hi: number; integer: boolean }> = [
      { key: "alert_min_risk", label: "Minimum alert risk score", lo: 0, hi: 100, integer: false },
      { key: "alert_dedup_window_seconds", label: "Alert deduplication window", lo: 10, hi: 86400, integer: true },
      { key: "anomaly_score_threshold", label: "Anomaly score threshold", lo: 0.5, hi: 0.9999, integer: false },
      { key: "repetition_window_seconds", label: "Repetition window", lo: 10, hi: 86400, integer: true },
      { key: "asset_criticality_bonus", label: "Critical asset bonus", lo: 0, hi: 30, integer: false },
    ];
    for (const n of numeric) {
      const v = parseNum(f[n.key]);
      if (v === null) return { error: `${n.label} must be a number.` };
      if (n.integer && !Number.isInteger(v)) return { error: `${n.label} must be a whole number.` };
      if (v < n.lo || v > n.hi) return { error: `${n.label} must be between ${n.lo} and ${n.hi}.` };
      if (v !== Number(patchable[n.key])) patch[n.key] = v;
    }

    // Critical assets
    const assets = f.critical_assets_text
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (assets.length > 200) return { error: "At most 200 critical assets can be listed." };
    const deduped: string[] = [];
    assets.forEach((a) => {
      if (!deduped.includes(a)) deduped.push(a);
    });
    const baseAssets = asArray<string>(patchable.critical_assets);
    if (JSON.stringify(deduped) !== JSON.stringify(baseAssets)) patch.critical_assets = deduped;

    // Simulation defaults
    const simBase = asRecord(patchable.simulation_defaults);
    const sim: Record<string, any> = {};
    if (f.sim_scenario !== String(simBase.scenario ?? "")) sim.scenario = f.sim_scenario;
    const simInts: Array<{ key: "records" | "duration_seconds" | "seed"; label: string; lo: number; hi: number }> = [
      { key: "records", label: "Simulation default records", lo: 10, hi: 5000 },
      { key: "duration_seconds", label: "Simulation default duration", lo: 1, hi: 3600 },
      { key: "seed", label: "Simulation default seed", lo: 0, hi: 2147483647 },
    ];
    for (const n of simInts) {
      const v = parseNum(f[`sim_${n.key}` as keyof ScoringForm] as string);
      if (v === null || !Number.isInteger(v)) return { error: `${n.label} must be a whole number.` };
      if (v < n.lo || v > n.hi) return { error: `${n.label} must be between ${n.lo} and ${n.hi}.` };
      if (v !== Number(simBase[n.key])) sim[n.key] = v;
    }
    const simRate = parseNum(f.sim_rate_per_second);
    if (simRate === null) return { error: "Simulation default rate must be a number." };
    if (simRate < 0.1 || simRate > 200) return { error: "Simulation default rate must be between 0.1 and 200 records/second." };
    if (simRate !== Number(simBase.rate_per_second)) sim.rate_per_second = simRate;
    const simBenign = parseNum(f.sim_benign_ratio);
    if (simBenign === null) return { error: "Simulation default benign ratio must be a number." };
    if (simBenign < 0.05 || simBenign > 0.95) return { error: "Simulation default benign ratio must be between 0.05 and 0.95." };
    if (simBenign !== Number(simBase.benign_ratio)) sim.benign_ratio = simBenign;
    if (Object.keys(sim).length > 0) patch.simulation_defaults = sim;

    // Monitoring defaults
    const monBase = asRecord(patchable.monitoring_defaults);
    const mon: Record<string, any> = {};
    if (f.mon_scenario !== String(monBase.scenario ?? "")) {
      if (f.mon_scenario === "guided_demo") return { error: "Continuous monitoring cannot use the bounded-only Guided demo scenario." };
      mon.scenario = f.mon_scenario;
    }
    const monRate = parseNum(f.mon_rate_per_second);
    if (monRate === null) return { error: "Monitoring default rate must be a number." };
    if (monRate < 0.1 || monRate > 50) return { error: "Monitoring default rate must be between 0.1 and 50 records/second." };
    if (monRate !== Number(monBase.rate_per_second)) mon.rate_per_second = monRate;
    const monDur = parseNum(f.mon_duration_seconds);
    if (monDur === null || !Number.isInteger(monDur)) return { error: "Monitoring default duration must be a whole number (0 means run until stopped)." };
    if (monDur < 0 || monDur > 86400) return { error: "Monitoring default duration must be between 0 and 86,400 seconds." };
    if (monDur !== Number(monBase.duration_seconds)) mon.duration_seconds = monDur;
    if (Object.keys(mon).length > 0) patch.monitoring_defaults = mon;

    return { patch };
  }

  async function save() {
    if (!form) return;
    setFormError(null);
    const built = buildPatch(form);
    if ("error" in built) {
      setFormError(built.error);
      return;
    }
    if (Object.keys(built.patch).length === 0) {
      toast.info("No changes to save.");
      return;
    }
    setSaving(true);
    try {
      const resp = await api("/settings", { method: "PATCH", body: { patch: built.patch } });
      toast.success(`Settings saved: ${asArray<string>(resp.updated).join(", ")}.`);
      settingsApi.reload();
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  function loadDefaults() {
    if (!data) return;
    const merged: Record<string, any> = { ...patchable };
    (["risk_weights", "severity_thresholds", "alert_min_risk", "alert_dedup_window_seconds", "anomaly_score_threshold", "repetition_window_seconds", "asset_criticality_bonus", "critical_assets", "simulation_defaults", "monitoring_defaults"] as const).forEach((k) => {
      if (defaults[k] !== undefined) merged[k] = defaults[k];
    });
    setForm(scoringFormFrom(merged));
    setFormError(null);
    toast.info("Default values loaded into the form. Review them and click Save to apply.");
  }

  if (settingsApi.loading && !data) return <Loading label="Loading settings…" />;
  if (settingsApi.error && !data) return <ErrorBox message={settingsApi.error} onRetry={settingsApi.reload} />;
  if (!data || !form) return null;

  const disabled = !isAdmin || saving;

  return (
    <div className="space-y-4">
      {!isAdmin && (
        <InfoNote tone="warn">
          You are signed in as an analyst. Scoring, simulation and monitoring settings are read-only for your role; an administrator must make changes.
        </InfoNote>
      )}
      {formError && <ErrorBox message={formError} />}

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <SlidersHorizontal size={16} className="text-accent" /> Risk &amp; scoring
          </span>
        }
        subtitle="How the hybrid engine turns model, anomaly, rule and repetition signals into a 0–100 risk score and a severity band."
        actions={<WeightSumBadge total={weightTotal} />}
      >
        <div className="space-y-4">
          <div>
            <SectionLabel>Signal weights</SectionLabel>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {RISK_WEIGHT_KEYS.map((k) => (
                <Field key={k} label={titleCase(k)} htmlFor={`rw-${k}`} hint={RISK_WEIGHT_HINTS[k]}>
                  <input
                    id={`rw-${k}`}
                    className="input"
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={form.rw[k] ?? ""}
                    onChange={(e) => setForm({ ...form, rw: { ...form.rw, [k]: e.target.value } })}
                    disabled={disabled}
                  />
                </Field>
              ))}
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">{String(notes.risk_weights ?? "")}</p>
          </div>

          <div>
            <SectionLabel>Severity thresholds (risk score cut-offs)</SectionLabel>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {SEVERITY_KEYS.map((k) => (
                <Field key={k} label={titleCase(k)} htmlFor={`sev-${k}`} hint={k === "low" ? "Scores below this are not banded" : k === "critical" ? "Must be ≤ 100" : undefined}>
                  <input
                    id={`sev-${k}`}
                    className="input"
                    type="number"
                    min={1}
                    max={100}
                    step={1}
                    value={form.sev[k] ?? ""}
                    onChange={(e) => setForm({ ...form, sev: { ...form.sev, [k]: e.target.value } })}
                    disabled={disabled}
                  />
                </Field>
              ))}
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">Thresholds must increase strictly: low &lt; medium &lt; high &lt; critical ≤ 100. Alerts are stored with the severity band derived from their risk score at detection time.</p>
          </div>

          <div>
            <SectionLabel>Alerting, anomaly &amp; repetition</SectionLabel>
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              <Field label="Minimum alert risk score" htmlFor="set-alert-min-risk" hint="0 – 100. A suspicious flow raises an alert when its risk reaches this value; malicious verdicts always alert.">
                <input id="set-alert-min-risk" className="input" type="number" min={0} max={100} step={1} value={form.alert_min_risk} onChange={(e) => setForm({ ...form, alert_min_risk: e.target.value })} disabled={disabled} />
              </Field>
              <Field label="Alert deduplication window (seconds)" htmlFor="set-dedup" hint="10 – 86,400. Repeat detections for the same source and category inside this window roll into the existing alert.">
                <input id="set-dedup" className="input" type="number" min={10} max={86400} step={10} value={form.alert_dedup_window_seconds} onChange={(e) => setForm({ ...form, alert_dedup_window_seconds: e.target.value })} disabled={disabled} />
              </Field>
              <Field label="Anomaly score threshold" htmlFor="set-anomaly-thr" hint="0.5 – 0.9999. Normalised Isolation Forest score above which behaviour counts as anomalous.">
                <input id="set-anomaly-thr" className="input" type="number" min={0.5} max={0.9999} step={0.01} value={form.anomaly_score_threshold} onChange={(e) => setForm({ ...form, anomaly_score_threshold: e.target.value })} disabled={disabled} />
              </Field>
              <Field label="Repetition window (seconds)" htmlFor="set-rep-window" hint="10 – 86,400. Look-back for repeated suspicious activity by the same source.">
                <input id="set-rep-window" className="input" type="number" min={10} max={86400} step={10} value={form.repetition_window_seconds} onChange={(e) => setForm({ ...form, repetition_window_seconds: e.target.value })} disabled={disabled} />
              </Field>
              <Field label="Critical asset risk bonus" htmlFor="set-asset-bonus" hint="0 – 30 points added to risk when a source or destination is listed as a critical asset.">
                <input id="set-asset-bonus" className="input" type="number" min={0} max={30} step={1} value={form.asset_criticality_bonus} onChange={(e) => setForm({ ...form, asset_criticality_bonus: e.target.value })} disabled={disabled} />
              </Field>
            </div>
          </div>

          <div>
            <Field label="Critical assets (one IPv4 or IPv6 address per line)" htmlFor="set-critical-assets" hint="Optional, up to 200 addresses. Traffic involving these hosts gets the criticality bonus. Use addresses from your own network inventory.">
              <textarea
                id="set-critical-assets"
                className="input min-h-[84px] font-mono text-xs"
                value={form.critical_assets_text}
                onChange={(e) => setForm({ ...form, critical_assets_text: e.target.value })}
                placeholder={"10.0.0.5\n192.168.1.10"}
                disabled={disabled}
              />
            </Field>
          </div>

          <div className="grid gap-3 border-t border-line pt-4 lg:grid-cols-2">
            <div>
              <SectionLabel>Simulation Lab defaults (bounded runs)</SectionLabel>
              <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
                <Field label="Scenario" htmlFor="set-sim-scenario">
                  <select id="set-sim-scenario" className="input" value={form.sim_scenario} onChange={(e) => setForm({ ...form, sim_scenario: e.target.value })} disabled={disabled}>
                    {SCENARIO_OPTIONS.map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.label}
                      </option>
                    ))}
                    {!SCENARIO_OPTIONS.some((s) => s.key === form.sim_scenario) && <option value={form.sim_scenario}>{form.sim_scenario}</option>}
                  </select>
                </Field>
                <Field label="Records" htmlFor="set-sim-records" hint="10 – 5,000">
                  <input id="set-sim-records" className="input" type="number" min={10} max={5000} step={10} value={form.sim_records} onChange={(e) => setForm({ ...form, sim_records: e.target.value })} disabled={disabled} />
                </Field>
                <Field label="Duration (s)" htmlFor="set-sim-duration" hint="1 – 3,600">
                  <input id="set-sim-duration" className="input" type="number" min={1} max={3600} step={1} value={form.sim_duration_seconds} onChange={(e) => setForm({ ...form, sim_duration_seconds: e.target.value })} disabled={disabled} />
                </Field>
                <Field label="Rate (records/s)" htmlFor="set-sim-rate" hint="0.1 – 200">
                  <input id="set-sim-rate" className="input" type="number" min={0.1} max={200} step={0.1} value={form.sim_rate_per_second} onChange={(e) => setForm({ ...form, sim_rate_per_second: e.target.value })} disabled={disabled} />
                </Field>
                <Field label="Seed" htmlFor="set-sim-seed" hint="0 – 2,147,483,647">
                  <input id="set-sim-seed" className="input" type="number" min={0} max={2147483647} step={1} value={form.sim_seed} onChange={(e) => setForm({ ...form, sim_seed: e.target.value })} disabled={disabled} />
                </Field>
                <Field label="Benign ratio" htmlFor="set-sim-benign" hint="0.05 – 0.95">
                  <input id="set-sim-benign" className="input" type="number" min={0.05} max={0.95} step={0.05} value={form.sim_benign_ratio} onChange={(e) => setForm({ ...form, sim_benign_ratio: e.target.value })} disabled={disabled} />
                </Field>
              </div>
            </div>
            <div>
              <SectionLabel>Continuous synthetic monitoring defaults</SectionLabel>
              <div className="grid gap-3 sm:grid-cols-3">
                <Field label="Scenario" htmlFor="set-mon-scenario">
                  <select id="set-mon-scenario" className="input" value={form.mon_scenario} onChange={(e) => setForm({ ...form, mon_scenario: e.target.value })} disabled={disabled}>
                    {SCENARIO_OPTIONS.filter((s) => s.continuous).map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.label}
                      </option>
                    ))}
                    {!SCENARIO_OPTIONS.some((s) => s.continuous && s.key === form.mon_scenario) && <option value={form.mon_scenario}>{form.mon_scenario}</option>}
                  </select>
                </Field>
                <Field label="Rate (records/s)" htmlFor="set-mon-rate" hint="0.1 – 50">
                  <input id="set-mon-rate" className="input" type="number" min={0.1} max={50} step={0.1} value={form.mon_rate_per_second} onChange={(e) => setForm({ ...form, mon_rate_per_second: e.target.value })} disabled={disabled} />
                </Field>
                <Field label="Duration (s)" htmlFor="set-mon-duration" hint="0 – 86,400. 0 = run until stopped.">
                  <input id="set-mon-duration" className="input" type="number" min={0} max={86400} step={1} value={form.mon_duration_seconds} onChange={(e) => setForm({ ...form, mon_duration_seconds: e.target.value })} disabled={disabled} />
                </Field>
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-muted">Guided demo is bounded-only and cannot be used for continuous monitoring. Synthetic traffic is generated by statistical templates; it never represents real network activity.</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-t border-line pt-3">
            <button type="button" className="btn btn-primary" onClick={save} disabled={disabled || unsavedCount === 0}>
              {saving ? <Loader2 size={15} className="animate-spin" /> : <Save size={15} />} Save scoring settings
            </button>
            <button type="button" className="btn" onClick={loadDefaults} disabled={disabled}>
              <RotateCcw size={14} /> Load defaults into form
            </button>
            {unsavedCount > 0 && <Chip tone="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300">Unsaved changes</Chip>}
            {!isAdmin && <span className="text-xs text-muted">Administrator role required to save.</span>}
          </div>
        </div>
      </Panel>

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Lock size={15} className="text-muted" /> Runtime limits &amp; environment (read-only)
          </span>
        }
        subtitle="These values come from environment variables / .env and restart the backend to change."
      >
        <KeyValue
          columns={4}
          items={[
            { label: "App version", value: String(runtime.app_version ?? "—") },
            { label: "Environment", value: String(runtime.environment ?? "—") },
            { label: "JWT secret configured", value: <BoolChip value={Boolean(runtime.jwt_secret_configured)} yes="Configured" no="Ephemeral" /> },
            { label: "Rate limiting", value: <BoolChip value={Boolean(runtime.rate_limit_enabled)} yes="Enabled" no="Disabled" /> },
            { label: "CORS origins", value: asArray<string>(runtime.cors_origins).join(", ") || "—" },
          ]}
        />
        <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3 lg:grid-cols-5">
          {Object.entries(asRecord(runtime.limits)).map(([k, v]) => (
            <div key={k} className="rounded-lg border border-line bg-panel2 px-2.5 py-2">
              <div className="text-[10px] uppercase tracking-wide text-muted">{titleCase(k)}</div>
              <div className="mt-0.5 font-semibold tabular-nums text-ink">{typeof v === "number" ? fmtNum(v) : String(v)}</div>
            </div>
          ))}
        </div>
        <p className="mt-2 text-[11px] leading-relaxed text-muted">{String(notes.trained_from_env ?? "")}</p>
      </Panel>
    </div>
  );
}

// ===========================================================================
// Detection rules
// ===========================================================================
interface RuleEditState {
  name: string;
  description: string;
  enabled: boolean;
  severity: string;
  window_seconds: string;
  params: Record<string, string>;
}

function RulesSection() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sse = useSseVersion(["rules"]);
  const rulesApi = useApi((signal) => api("/rules", { signal }), [sse], { intervalMs: 30000 });
  const settingsApi = useApi((signal) => api("/settings", { signal }), [sse], { intervalMs: 60000 });
  const rules: any[] = asArray(rulesApi.data?.items);
  const severityOrder: string[] = asArray<string>(settingsApi.data?.severity_order);
  const weightBySeverity = asRecord(settingsApi.data?.rule_weights_by_severity);
  const ruleNotes: string[] = asArray<string>(rulesApi.data?.notes);

  const [editing, setEditing] = useState<any | null>(null);
  const [form, setForm] = useState<RuleEditState | null>(null);
  const [editError, setEditError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [togglingKey, setTogglingKey] = useState<string | null>(null);

  function openEdit(rule: any) {
    const params: Record<string, string> = {};
    Object.entries(asRecord(rule.params)).forEach(([k, v]) => {
      params[k] = String(v);
    });
    setEditing(rule);
    setForm({
      name: String(rule.name ?? ""),
      description: String(rule.description ?? ""),
      enabled: Boolean(rule.enabled),
      severity: String(rule.severity ?? "medium"),
      window_seconds: String(rule.window_seconds ?? 0),
      params,
    });
    setEditError(null);
  }

  async function quickToggle(rule: any, next: boolean) {
    setTogglingKey(rule.rule_key);
    try {
      await api(`/rules/${encodeURIComponent(rule.rule_key)}`, { method: "PATCH", body: { enabled: next } });
      toast.success(`Rule “${rule.name}” ${next ? "enabled" : "disabled"}.`);
      rulesApi.reload();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setTogglingKey(null);
    }
  }

  async function saveRule() {
    if (!editing || !form) return;
    setEditError(null);
    const perFlow = PER_FLOW_RULES.has(editing.rule_key);
    const changes: Record<string, any> = {};

    const name = form.name.trim();
    if (name !== editing.name) {
      if (name.length < 3 || name.length > 160) {
        setEditError("Rule name must be between 3 and 160 characters.");
        return;
      }
      changes.name = name;
    }
    const desc = form.description.trim();
    if (desc !== String(editing.description ?? "")) changes.description = desc;
    if (form.enabled !== Boolean(editing.enabled)) changes.enabled = form.enabled;
    if (form.severity !== editing.severity) changes.severity = form.severity;

    const win = parseNum(form.window_seconds);
    if (win === null || !Number.isInteger(win)) {
      setEditError("Window must be a whole number of seconds.");
      return;
    }
    if (perFlow && win !== 0) {
      setEditError("This is a per-flow rule; the window must stay 0.");
      return;
    }
    if (!perFlow && (win < 10 || win > 3600)) {
      setEditError("Windowed rules require a window between 10 and 3,600 seconds.");
      return;
    }
    if (win !== Number(editing.window_seconds)) changes.window_seconds = win;

    const baseParams = asRecord(editing.params);
    const paramChanges: Record<string, number> = {};
    for (const [key, raw] of Object.entries(form.params)) {
      const bounds = PARAM_BOUNDS[key];
      const value = parseNum(raw);
      if (value === null) {
        setEditError(`Parameter “${key}” must be a number.`);
        return;
      }
      if (bounds) {
        const [lo, hi, isInt] = bounds;
        if (isInt && !Number.isInteger(value)) {
          setEditError(`Parameter “${key}” must be a whole number.`);
          return;
        }
        if (value < lo || value > hi) {
          setEditError(`Parameter “${key}” must be between ${lo.toLocaleString()} and ${hi.toLocaleString()}.`);
          return;
        }
      }
      if (value !== Number(baseParams[key])) paramChanges[key] = value;
    }
    if (editing.rule_key === "outbound_volume") {
      const single = paramChanges.min_single_flow_bytes ?? Number(baseParams.min_single_flow_bytes);
      const windowed = paramChanges.min_window_outbound_bytes ?? Number(baseParams.min_window_outbound_bytes);
      if (single > windowed) {
        setEditError("min_single_flow_bytes should not exceed min_window_outbound_bytes.");
        return;
      }
    }
    if (Object.keys(paramChanges).length > 0) changes.params = paramChanges;

    if (Object.keys(changes).length === 0) {
      setEditError("No effective changes to save.");
      return;
    }

    setSaving(true);
    try {
      await api(`/rules/${encodeURIComponent(editing.rule_key)}`, { method: "PATCH", body: changes });
      toast.success(`Rule “${changes.name ?? editing.name}” updated.`);
      setEditing(null);
      setForm(null);
      rulesApi.reload();
    } catch (err) {
      setEditError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  const severityChoices = (severityOrder.length ? severityOrder : ["informational", "low", "medium", "high", "critical"]).filter((s) => s !== "informational" || editing?.rule_key === "custom");
  const enabledCount = rules.filter((r) => r.enabled).length;

  return (
    <div className="space-y-4">
      {!isAdmin && (
        <InfoNote tone="warn">
          Signed in as an analyst: detection rules are visible but read-only. Enabling, disabling and tuning rules requires an administrator.
        </InfoNote>
      )}

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Shield size={16} className="text-accent" /> Defensive detection rules
            <Chip>{fmtNum(enabledCount)} of {fmtNum(rules.length)} enabled</Chip>
          </span>
        }
        subtitle="Rules only evaluate flow telemetry; they never send traffic or block anything. A firing rule contributes the rules signal to the hybrid risk score."
        actions={
          <button type="button" className="btn btn-sm" onClick={rulesApi.reload} disabled={rulesApi.loading}>
            <RefreshCw size={13} className={rulesApi.loading ? "animate-spin" : ""} /> Refresh
          </button>
        }
        bodyClassName="p-0"
      >
        {rulesApi.error && !rulesApi.data && (
          <div className="p-4">
            <ErrorBox message={rulesApi.error} onRetry={rulesApi.reload} />
          </div>
        )}
        {rulesApi.loading && !rulesApi.data && <Loading label="Loading detection rules…" />}
        {rulesApi.data && rules.length === 0 && (
          <EmptyState icon={Shield} title="No detection rules found">
            Built-in defensive rules are seeded automatically on backend start. Restart the backend or check the server logs if this list stays empty.
          </EmptyState>
        )}
        {rules.length > 0 && (
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr>
                  <th>Enabled</th>
                  <th>Rule</th>
                  <th>Category hint</th>
                  <th>Severity</th>
                  <th className="text-right">Weight</th>
                  <th className="text-right">Window</th>
                  <th>Parameters</th>
                  <th className="text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {rules.map((rule) => (
                  <tr key={rule.rule_key}>
                    <td>
                      <Toggle
                        checked={Boolean(rule.enabled)}
                        onChange={(next) => quickToggle(rule, next)}
                        disabled={!isAdmin || togglingKey !== null}
                        label={`${rule.enabled ? "Disable" : "Enable"} rule ${rule.name}`}
                      />
                    </td>
                    <td className="max-w-[320px]">
                      <div className="font-medium text-ink">{rule.name}</div>
                      <div className="mono text-muted">{rule.rule_key}</div>
                      <div className="mt-0.5 text-[11px] leading-relaxed text-muted">{rule.description}</div>
                    </td>
                    <td className="whitespace-nowrap text-xs">{rule.category_hint}</td>
                    <td>
                      <Chip tone={severityTone(rule.severity)}>{titleCase(rule.severity)}</Chip>
                    </td>
                    <td className="text-right text-xs tabular-nums">{fmtNum(Number(weightBySeverity[rule.severity] ?? rule.weight ?? 0), 2)}</td>
                    <td className="whitespace-nowrap text-right text-xs tabular-nums">
                      {Number(rule.window_seconds) === 0 ? <span className="text-muted">per-flow</span> : `${fmtNum(Number(rule.window_seconds))} s`}
                    </td>
                    <td>
                      <div className="flex flex-wrap gap-1">
                        {Object.entries(asRecord(rule.params)).map(([k, v]) => (
                          <span key={k} className="mono rounded border border-line bg-panel2 px-1.5 py-0.5 text-[10px] text-ink/85">
                            {k}={String(v)}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="text-right">
                      <button type="button" className="btn btn-sm" onClick={() => openEdit(rule)} title={isAdmin ? "Edit this rule" : "View this rule (read-only)"}>
                        {isAdmin ? <Pencil size={12} /> : <Lock size={12} />} {isAdmin ? "Edit" : "View"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {ruleNotes.length > 0 && (
        <InfoNote>
          <ul className="list-disc space-y-1 pl-4">
            {ruleNotes.map((n, i) => (
              <li key={i}>{n}</li>
            ))}
          </ul>
        </InfoNote>
      )}

      <Modal
        open={Boolean(editing && form)}
        onClose={() => {
          if (saving) return;
          setEditing(null);
          setForm(null);
        }}
        wide
        title={
          <span className="flex flex-wrap items-center gap-2">
            {isAdmin ? "Edit rule" : "Rule details"} <span className="mono text-xs text-muted">{editing?.rule_key}</span>
          </span>
        }
        footer={
          <>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setEditing(null);
                setForm(null);
              }}
              disabled={saving}
            >
              {isAdmin ? "Cancel" : "Close"}
            </button>
            {isAdmin && (
              <button type="button" className="btn btn-primary" onClick={saveRule} disabled={saving}>
                {saving ? <Loader2 size={14} className="animate-spin" /> : <Save size={14} />} Save rule
              </button>
            )}
          </>
        }
      >
        {editing && form && (
          <div className="space-y-3">
            {!isAdmin && <InfoNote tone="warn">Read-only: rule changes require an administrator.</InfoNote>}
            {editError && <ErrorBox message={editError} />}
            <Field label="Rule name" htmlFor="rule-name" hint="3 – 160 characters">
              <input id="rule-name" className="input" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} disabled={!isAdmin || saving} maxLength={160} />
            </Field>
            <Field label="Description" htmlFor="rule-description">
              <textarea id="rule-description" className="input min-h-[72px]" value={form.description} onChange={(e) => setForm({ ...form, description: e.target.value })} disabled={!isAdmin || saving} maxLength={1000} />
            </Field>
            <div className="grid gap-3 sm:grid-cols-3">
              <div>
                <SectionLabel>Enabled</SectionLabel>
                <div className="flex h-[34px] items-center gap-2">
                  <Toggle checked={form.enabled} onChange={(next) => setForm({ ...form, enabled: next })} disabled={!isAdmin || saving} label="Rule enabled" />
                  <span className="text-xs text-muted">{form.enabled ? "Rule will be evaluated" : "Rule is suppressed"}</span>
                </div>
              </div>
              <Field label="Severity" htmlFor="rule-severity" hint="Severity sets the rule's weight in the risk score.">
                <select id="rule-severity" className="input" value={form.severity} onChange={(e) => setForm({ ...form, severity: e.target.value })} disabled={!isAdmin || saving}>
                  {severityChoices.map((s) => (
                    <option key={s} value={s}>
                      {titleCase(s)}
                    </option>
                  ))}
                  {!severityChoices.includes(form.severity) && <option value={form.severity}>{titleCase(form.severity)}</option>}
                </select>
              </Field>
              <Field
                label="Window (seconds)"
                htmlFor="rule-window"
                hint={PER_FLOW_RULES.has(editing.rule_key) ? "Per-flow rule: window must stay 0." : "10 – 3,600 seconds."}
              >
                <input
                  id="rule-window"
                  className="input"
                  type="number"
                  min={PER_FLOW_RULES.has(editing.rule_key) ? 0 : 10}
                  max={PER_FLOW_RULES.has(editing.rule_key) ? 0 : 3600}
                  step={1}
                  value={form.window_seconds}
                  onChange={(e) => setForm({ ...form, window_seconds: e.target.value })}
                  disabled={!isAdmin || saving || PER_FLOW_RULES.has(editing.rule_key)}
                />
              </Field>
            </div>
            <div>
              <SectionLabel>Threshold parameters</SectionLabel>
              {Object.keys(form.params).length === 0 ? (
                <p className="text-xs text-muted">This rule has no editable parameters.</p>
              ) : (
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {Object.entries(form.params).map(([key, raw]) => {
                    const bounds = PARAM_BOUNDS[key];
                    return (
                      <Field
                        key={key}
                        label={<span className="mono">{key}</span>}
                        htmlFor={`rule-param-${key}`}
                        hint={bounds ? `${bounds[2] ? "Whole number" : "Number"} · ${bounds[0].toLocaleString()} – ${bounds[1].toLocaleString()}` : undefined}
                      >
                        <input
                          id={`rule-param-${key}`}
                          className="input"
                          type="number"
                          step={bounds?.[2] ? 1 : "any"}
                          min={bounds?.[0]}
                          max={bounds?.[1]}
                          value={raw}
                          onChange={(e) => setForm({ ...form, params: { ...form.params, [key]: e.target.value } })}
                          disabled={!isAdmin || saving}
                        />
                      </Field>
                    );
                  })}
                </div>
              )}
              {editing.rule_key === "outbound_volume" && (
                <p className="mt-2 text-[11px] leading-relaxed text-muted">min_single_flow_bytes must not exceed min_window_outbound_bytes.</p>
              )}
            </div>
            <p className="text-[11px] leading-relaxed text-muted">
              Changes take effect immediately for subsequent detections and are recorded in the audit log. Previously stored alerts keep the evidence and severity they were created with.
            </p>
          </div>
        )}
      </Modal>
    </div>
  );
}

// ===========================================================================
// Live capture
// ===========================================================================
function CaptureSection() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sse = useSseVersion(["capture", "settings"]);
  const statusApi = useApi((signal) => api("/capture/status", { signal }), [sse], { intervalMs: 30000 });
  const payload = statusApi.data;
  const preflight = asRecord(payload?.preflight);
  const prefs = asRecord(payload?.preferences);
  const limits = asRecord(payload?.settings);
  const status = asRecord(payload?.status);
  const maxCapture = Number(limits.max_capture_seconds ?? 300);
  const interfaces: any[] = asArray(preflight.interfaces);

  const [form, setForm] = useState({ enabled: false, default_duration_seconds: "60", max_duration_seconds: "300", idle_timeout_seconds: "15", max_packets: "20000" });
  const [saving, setSaving] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const prefsSig = JSON.stringify(prefs);
  useEffect(() => {
    setForm({
      enabled: Boolean(prefs.enabled),
      default_duration_seconds: String(prefs.default_duration_seconds ?? 60),
      max_duration_seconds: String(prefs.max_duration_seconds ?? Math.min(300, maxCapture)),
      idle_timeout_seconds: String(prefs.idle_timeout_seconds ?? 15),
      max_packets: String(prefs.max_packets ?? 20000),
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefsSig]);

  const available = Boolean(preflight.available);
  const enabledNow = Boolean(prefs.enabled);

  async function refreshPreflight() {
    setRefreshing(true);
    setError(null);
    try {
      await api("/capture/preflight", { method: "POST", params: { refresh: true } });
      statusApi.reload();
      toast.info("Preflight refreshed: Npcap, privileges and interfaces were re-checked.");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setRefreshing(false);
    }
  }

  async function save() {
    setError(null);
    const defDur = parseNum(form.default_duration_seconds);
    const maxDur = parseNum(form.max_duration_seconds);
    const idle = parseNum(form.idle_timeout_seconds);
    const maxPk = parseNum(form.max_packets);
    if (defDur === null || !Number.isInteger(defDur) || defDur < 5 || defDur > maxCapture) {
      setError(`Default duration must be a whole number between 5 and ${maxCapture} seconds (server maximum).`);
      return;
    }
    if (maxDur === null || !Number.isInteger(maxDur) || maxDur < 5 || maxDur > maxCapture) {
      setError(`Maximum duration must be a whole number between 5 and ${maxCapture} seconds (server maximum).`);
      return;
    }
    if (defDur > maxDur) {
      setError("Default duration cannot exceed the maximum duration.");
      return;
    }
    if (idle === null || !Number.isInteger(idle) || idle < 2 || idle > 300) {
      setError("Idle finalisation timeout must be a whole number between 2 and 300 seconds.");
      return;
    }
    if (maxPk === null || !Number.isInteger(maxPk) || maxPk < 100 || maxPk > 500000) {
      setError("Max packets must be a whole number between 100 and 500,000.");
      return;
    }
    setSaving(true);
    try {
      await api("/settings", {
        method: "PATCH",
        body: {
          patch: {
            capture_preferences: {
              enabled: form.enabled,
              default_duration_seconds: defDur,
              max_duration_seconds: maxDur,
              idle_timeout_seconds: idle,
              max_packets: maxPk,
            },
          },
        },
      });
      toast.success(form.enabled ? "Live capture enabled. Signed-in users can now start an authorized passive capture from the Simulation Lab." : "Live capture disabled. Start requests will be refused until it is enabled again.");
      statusApi.reload();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  if (statusApi.loading && !payload) return <Loading label="Checking live capture capability and preferences…" />;
  if (statusApi.error && !payload) return <ErrorBox message={statusApi.error} onRetry={statusApi.reload} />;

  return (
    <div className="space-y-4">
      <InfoNote tone="warn">
        <strong>Passive capture is disabled by default and never stores packet payloads.</strong> Enabling it is an administrator decision. It only becomes usable on a host where the live preflight passes (Npcap installed on Windows, or libpcap / CAP_NET_RAW elsewhere). Synthetic simulation, dataset analysis and offline PCAP analysis work without Npcap or administrator rights.
      </InfoNote>

      {error && <ErrorBox message={error} />}

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Radio size={16} className="text-accent" /> Live capture controls
            <Chip tone={enabledNow ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300" : "border-line bg-raised text-muted"}>{enabledNow ? "Enabled" : "Disabled"}</Chip>
          </span>
        }
        subtitle="Administrators enable or disable passive capture here and set the limits offered in the Simulation Lab. Starting a capture still requires explicit per-session authorization."
      >
        {!isAdmin && (
          <InfoNote tone="warn">
            Signed in as an analyst: capture preferences are read-only. Ask an administrator to enable live capture from this page.
          </InfoNote>
        )}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-panel2 px-3 py-3">
          <div className="min-w-0">
            <div className="text-sm font-semibold text-ink">Allow authorized passive live capture</div>
            <p className="mt-0.5 max-w-3xl text-[11px] leading-relaxed text-muted">
              When off, the backend refuses every capture start request. Turning this on does not start anything and does not bypass the Npcap preflight or the per-session authorization checkbox.
            </p>
          </div>
          <Toggle
            checked={form.enabled}
            onChange={(next) => {
              if (next && !available) {
                toast.info("Npcap is not available on this host yet. You can still enable the preference, but capture starts will remain blocked by the preflight until the environment is fixed.");
              }
              setForm({ ...form, enabled: next });
            }}
            disabled={!isAdmin || saving}
            label="Enable live capture"
          />
        </div>

        <div className="mt-3 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <Field label="Default duration (seconds)" htmlFor="cap-default-duration" hint={`5 – ${maxCapture}. Pre-filled in the capture form.`}>
            <input id="cap-default-duration" className="input" type="number" min={5} max={maxCapture} step={1} value={form.default_duration_seconds} onChange={(e) => setForm({ ...form, default_duration_seconds: e.target.value })} disabled={!isAdmin || saving} />
          </Field>
          <Field label="Maximum duration (seconds)" htmlFor="cap-max-duration" hint={`5 – ${maxCapture}. Server environment maximum is ${maxCapture} s.`}>
            <input id="cap-max-duration" className="input" type="number" min={5} max={maxCapture} step={1} value={form.max_duration_seconds} onChange={(e) => setForm({ ...form, max_duration_seconds: e.target.value })} disabled={!isAdmin || saving} />
          </Field>
          <Field label="Idle finalisation timeout (seconds)" htmlFor="cap-idle" hint="2 – 300. A flow is finalised after this much inactivity and then scored.">
            <input id="cap-idle" className="input" type="number" min={2} max={300} step={1} value={form.idle_timeout_seconds} onChange={(e) => setForm({ ...form, idle_timeout_seconds: e.target.value })} disabled={!isAdmin || saving} />
          </Field>
          <Field label="Max packets per capture" htmlFor="cap-max-packets" hint="100 – 500,000. Capture stops cleanly when this many IP packets are seen.">
            <input id="cap-max-packets" className="input" type="number" min={100} max={500000} step={100} value={form.max_packets} onChange={(e) => setForm({ ...form, max_packets: e.target.value })} disabled={!isAdmin || saving} />
          </Field>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-primary" onClick={save} disabled={!isAdmin || saving}>
            {saving ? <Loader2 size={15} className="animate-spin" /> : <Save size={15} />} Save capture preferences
          </button>
          <Link to="/simulation?tab=live" className="btn btn-sm">
            <Play size={13} /> Open Live Capture in Simulation Lab
          </Link>
          {available && !enabledNow && <span className="text-[11px] text-muted">Environment is ready — remember to enable and save.</span>}
          {!available && enabledNow && <span className="text-[11px] text-amber-600 dark:text-amber-300">Enabled in settings, but the live environment check below is not passing yet.</span>}
        </div>
      </Panel>

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Server size={16} className="text-accent" /> Live environment check
            {available ? <Chip tone="border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300">Environment ready</Chip> : <Chip tone="border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300">Not available on this host</Chip>}
          </span>
        }
        subtitle={preflight.checked_at ? `Checked ${fmtDateTime(preflight.checked_at)} (${timeAgo(preflight.checked_at)}) · ${preflight.platform ?? ""} · Python ${preflight.python ?? ""}` : "Environment preflight"}
        actions={
          <button type="button" className="btn btn-sm" onClick={refreshPreflight} disabled={refreshing}>
            <RefreshCw size={13} className={refreshing ? "animate-spin" : ""} /> Refresh preflight
          </button>
        }
      >
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
          {[
            { label: "Capture available", node: <BoolChip value={available} yes="Available" no="Unavailable" /> },
            { label: "Enabled in settings", node: <BoolChip value={enabledNow} yes="Enabled" no="Disabled" /> },
            { label: "Npcap installed", node: <BoolChip value={preflight.npcap_installed} /> },
            { label: "Administrator", node: <BoolChip value={preflight.is_admin} /> },
            { label: "Scapy available", node: <BoolChip value={preflight.scapy_available} /> },
            { label: "Scapy using Npcap", node: <BoolChip value={preflight.use_pcap} /> },
            { label: "Interfaces found", node: <Chip>{fmtNum(interfaces.length)}</Chip> },
            { label: "Capture state", node: <Chip>{titleCase(String(status.status ?? "idle"))}</Chip> },
          ].map((item) => (
            <div key={item.label} className="rounded-lg border border-line bg-panel2 px-2.5 py-2">
              <div className="mb-1 text-[10px] uppercase tracking-wide text-muted">{item.label}</div>
              {item.node}
            </div>
          ))}
        </div>

        {!available && (
          <div className="mt-3">
            <InfoNote tone="warn">
              <div className="font-semibold">Live capture cannot start on this host right now.</div>
              <div className="mt-1 whitespace-pre-wrap">{String(preflight.reason || "The preflight check did not report a reason.")}</div>
              <div className="mt-1.5">
                This is a real capability check, not a simulation: if Npcap or privileges are missing, the capture pipeline cannot read packets here. Modes 1–2 (synthetic simulation and offline analysis) remain fully available.
              </div>
            </InfoNote>
          </div>
        )}
        {available && !enabledNow && (
          <div className="mt-3">
            <InfoNote tone="warn">
              The environment is ready, but live capture is currently <strong>disabled in settings</strong>. Turn on the preference above and save before starting a capture.
            </InfoNote>
          </div>
        )}
        {preflight.guidance && (
          <details className="mt-3 rounded-lg border border-line bg-panel2 px-3 py-2 text-xs text-muted" open={!available}>
            <summary className="cursor-pointer font-semibold text-ink">Npcap / Windows setup guidance</summary>
            <p className="mt-2 whitespace-pre-wrap leading-relaxed">{String(preflight.guidance)}</p>
          </details>
        )}
        <p className="mt-3 text-[11px] leading-relaxed text-muted">
          Preflight fields: <span className="mono">available</span>, <span className="mono">npcap_installed</span>, <span className="mono">is_admin</span>, <span className="mono">scapy_available</span>, <span className="mono">use_pcap</span>, <span className="mono">interfaces</span>. On Windows, Npcap must be installed and the backend may need elevated privileges to list and open adapters.
        </p>
      </Panel>
    </div>
  );
}

// ===========================================================================
// Retention
// ===========================================================================
function RetentionSection() {
  const toast = useToast();
  const { isAdmin } = useAuth();
  const sse = useSseVersion(["settings"], 2000);
  const settingsApi = useApi((signal) => api("/settings", { signal }), [sse], { intervalMs: 60000 });
  const patchable = asRecord(settingsApi.data?.patchable);
  const base = asRecord(patchable.retention_days);

  const [form, setForm] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [running, setRunning] = useState(false);
  const [lastRun, setLastRun] = useState<Record<string, any> | null>(null);

  const sig = JSON.stringify(base);
  useEffect(() => {
    const next: Record<string, string> = {};
    RETENTION_KEYS.forEach((r) => {
      next[r.key] = String(base[r.key] ?? 30);
    });
    setForm(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig]);

  const dirty = RETENTION_KEYS.some((r) => Number(form[r.key]) !== Number(base[r.key]));

  async function save() {
    setError(null);
    const patchDays: Record<string, number> = {};
    for (const r of RETENTION_KEYS) {
      const v = parseNum(form[r.key] ?? "");
      if (v === null || !Number.isInteger(v) || v < 1 || v > 3650) {
        setError(`“${r.label}” retention must be a whole number of days between 1 and 3,650.`);
        return;
      }
      if (v !== Number(base[r.key])) patchDays[r.key] = v;
    }
    if (Object.keys(patchDays).length === 0) {
      toast.info("No changes to save.");
      return;
    }
    setSaving(true);
    try {
      await api("/settings", { method: "PATCH", body: { patch: { retention_days: patchDays } } });
      toast.success("Retention windows updated.");
      settingsApi.reload();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  async function runCleanup() {
    setRunning(true);
    setError(null);
    try {
      const resp = await api("/settings/retention/run", { method: "POST" });
      setLastRun({ removed: asRecord(resp.removed), total: Number(resp.total ?? 0) });
      toast.success(resp.total > 0 ? `Retention cleanup removed ${fmtNum(resp.total)} old record(s).` : "Retention cleanup ran; nothing was older than the configured windows.");
      setConfirmOpen(false);
    } catch (err) {
      setError(errorMessage(err));
      setConfirmOpen(false);
    } finally {
      setRunning(false);
    }
  }

  if (settingsApi.loading && !settingsApi.data) return <Loading label="Loading retention settings…" />;
  if (settingsApi.error && !settingsApi.data) return <ErrorBox message={settingsApi.error} onRetry={settingsApi.reload} />;

  return (
    <div className="space-y-4">
      {!isAdmin && <InfoNote tone="warn">Signed in as an analyst: retention settings and cleanup are read-only. An administrator must change or run them.</InfoNote>}
      {error && <ErrorBox message={error} />}
      {lastRun && (
        <InfoNote>
          <strong>Last cleanup run:</strong> {fmtNum(lastRun.total)} record(s) removed —{" "}
          {Object.entries(asRecord(lastRun.removed))
            .map(([k, v]) => `${k}: ${fmtNum(Number(v))}`)
            .join(" · ")}
          .
        </InfoNote>
      )}

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Clock size={16} className="text-accent" /> Data retention windows
          </span>
        }
        subtitle="Records older than these windows are removed when cleanup runs. Cleanup is manual or can be scheduled externally against POST /api/v1/settings/retention/run with an administrator token."
      >
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
          {RETENTION_KEYS.map((r) => (
            <Field key={r.key} label={r.label} htmlFor={`ret-${r.key}`} hint={`${r.hint}. Days: 1 – 3,650.`}>
              <input
                id={`ret-${r.key}`}
                className="input"
                type="number"
                min={1}
                max={3650}
                step={1}
                value={form[r.key] ?? ""}
                onChange={(e) => setForm({ ...form, [r.key]: e.target.value })}
                disabled={!isAdmin || saving}
              />
            </Field>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <button type="button" className="btn btn-primary" onClick={save} disabled={!isAdmin || saving || !dirty}>
            {saving ? <Loader2 size={15} className="animate-spin" /> : <Save size={15} />} Save retention windows
          </button>
          <button type="button" className="btn btn-danger" onClick={() => setConfirmOpen(true)} disabled={!isAdmin || saving || running}>
            <Trash2 size={14} /> Run cleanup now
          </button>
          {dirty && <Chip tone="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300">Unsaved changes</Chip>}
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-muted">
          Flows, alerts, audit logs, simulation runs and reports are deleted from SQLite; report files are removed from disk as well. Incidents, datasets, trained models and alerts still referenced by an incident are not touched by flow or alert retention. Cleanup is recorded in the audit log.
        </p>
      </Panel>

      <Modal
        open={confirmOpen}
        onClose={() => (running ? undefined : setConfirmOpen(false))}
        title="Run retention cleanup now?"
        footer={
          <>
            <button type="button" className="btn" onClick={() => setConfirmOpen(false)} disabled={running}>
              Cancel
            </button>
            <button type="button" className="btn btn-danger" onClick={runCleanup} disabled={running}>
              {running ? <Loader2 size={14} className="animate-spin" /> : <Trash2 size={14} />} {running ? "Running cleanup…" : "Run cleanup"}
            </button>
          </>
        }
      >
        <div className="space-y-3 text-sm text-ink/85">
          <p>This permanently deletes every flow, alert, audit entry, simulation run and report older than the configured windows above. It cannot be undone.</p>
          <InfoNote tone="warn">
            Current windows:{" "}
            {RETENTION_KEYS.map((r) => `${r.label}: ${form[r.key] ?? base[r.key]}d`).join(" · ")}. Active datasets, models, incidents and users are kept.
          </InfoNote>
        </div>
      </Modal>
    </div>
  );
}

// ===========================================================================
// Users
// ===========================================================================
interface UserRow {
  id: number;
  username: string;
  email?: string | null;
  full_name?: string | null;
  role: "admin" | "analyst";
  is_active: boolean;
  created_at?: string;
  last_login_at?: string | null;
}

function UserModal({
  open,
  target,
  onClose,
  onSaved,
}: {
  open: boolean;
  target: UserRow | null;
  onClose: () => void;
  onSaved: () => void;
}) {
  const toast = useToast();
  const { user: me, passwordPolicy } = useAuth();
  const isEdit = Boolean(target);
  const [form, setForm] = useState({ username: "", password: "", role: "analyst", email: "", full_name: "", is_active: true });
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    setError(null);
    if (target) {
      setForm({
        username: target.username,
        password: "",
        role: target.role,
        email: target.email ?? "",
        full_name: target.full_name ?? "",
        is_active: Boolean(target.is_active),
      });
    } else {
      setForm({ username: "", password: "", role: "analyst", email: "", full_name: "", is_active: true });
    }
  }, [open, target]);

  const editingSelf = Boolean(target && me && target.id === me.id);

  async function submit() {
    setError(null);
    if (!isEdit) {
      const username = form.username.trim();
      if (!/^[A-Za-z0-9_.-]{3,32}$/.test(username)) {
        setError("Username must be 3–32 characters using letters, digits, dot, underscore or hyphen.");
        return;
      }
      const issue = passwordIssue(form.password, passwordPolicy);
      if (issue) {
        setError(issue);
        return;
      }
      setSaving(true);
      try {
        await api("/users", {
          method: "POST",
          body: {
            username,
            password: form.password,
            role: form.role,
            email: form.email.trim() || null,
            full_name: form.full_name.trim() || null,
          },
        });
        toast.success(`User “${username}” created with role ${form.role}.`);
        onSaved();
      } catch (err) {
        setError(errorMessage(err));
      } finally {
        setSaving(false);
      }
      return;
    }

    if (!target) return;
    const changes: Record<string, any> = {};
    if (form.role !== target.role) changes.role = form.role;
    if (form.is_active !== Boolean(target.is_active)) changes.is_active = form.is_active;
    const email = form.email.trim();
    if (email !== (target.email ?? "")) changes.email = email || null;
    const fullName = form.full_name.trim();
    if (fullName !== (target.full_name ?? "")) changes.full_name = fullName || null;
    if (form.password) {
      const issue = passwordIssue(form.password, passwordPolicy);
      if (issue) {
        setError(issue);
        return;
      }
      changes.password = form.password;
    }
    if (Object.keys(changes).length === 0) {
      setError("No changes to apply.");
      return;
    }
    setSaving(true);
    try {
      await api(`/users/${target.id}`, { method: "PATCH", body: changes });
      toast.success(`User “${target.username}” updated.${changes.password ? " Their password was reset." : ""}`);
      onSaved();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <Modal
      open={open}
      onClose={() => {
        if (!saving) onClose();
      }}
      title={isEdit ? `Edit user · ${target?.username ?? ""}` : "Create user"}
      footer={
        <>
          <button type="button" className="btn" onClick={onClose} disabled={saving}>
            Cancel
          </button>
          <button type="button" className="btn btn-primary" onClick={submit} disabled={saving}>
            {saving ? <Loader2 size={14} className="animate-spin" /> : isEdit ? <Save size={14} /> : <UserPlus size={14} />} {isEdit ? "Save changes" : "Create user"}
          </button>
        </>
      }
    >
      <div className="space-y-3">
        {error && <ErrorBox message={error} />}
        {!isEdit && (
          <Field label="Username" htmlFor="user-username" hint="3 – 32 characters: letters, digits, dot, underscore or hyphen. Must be unique.">
            <input id="user-username" className="input" value={form.username} onChange={(e) => setForm({ ...form, username: e.target.value })} disabled={saving} autoComplete="off" />
          </Field>
        )}
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Role" htmlFor="user-role" hint="Administrators manage settings, rules, users, models and capture; analysts investigate and operate detection.">
            <select id="user-role" className="input" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as "admin" | "analyst" })} disabled={saving || editingSelf}>
              <option value="analyst">Security analyst</option>
              <option value="admin">Administrator</option>
            </select>
          </Field>
          {isEdit && (
            <div>
              <SectionLabel>Account status</SectionLabel>
              <div className="flex h-[34px] items-center gap-2">
                <Toggle checked={form.is_active} onChange={(next) => setForm({ ...form, is_active: next })} disabled={saving || editingSelf} label="Account active" />
                <span className="text-xs text-muted">{form.is_active ? "Active — can sign in" : "Inactive — sign-in blocked"}</span>
              </div>
              {editingSelf && <span className="mt-1 block text-[11px] text-muted">You cannot deactivate or demote your own account here.</span>}
            </div>
          )}
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label="Full name (optional)" htmlFor="user-fullname">
            <input id="user-fullname" className="input" maxLength={120} value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} disabled={saving} />
          </Field>
          <Field label="Email (optional)" htmlFor="user-email">
            <input id="user-email" className="input" type="email" maxLength={255} value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} disabled={saving} autoComplete="off" />
          </Field>
        </div>
        <Field
          label={isEdit ? "Reset password (leave blank to keep current)" : "Password"}
          htmlFor="user-password"
          hint={
            <span>
              {passwordPolicy.requirements.join(" · ")}
              {passwordPolicy.max_bytes ? ` · at most ${passwordPolicy.max_bytes} bytes` : ""}
            </span>
          }
        >
          <input
            id="user-password"
            className="input"
            type="password"
            value={form.password}
            onChange={(e) => setForm({ ...form, password: e.target.value })}
            disabled={saving}
            autoComplete="new-password"
            placeholder={isEdit ? "Unchanged" : "Temporary password to share securely"}
          />
        </Field>
        {isEdit && editingSelf && <InfoNote>Changes to your own name, email and password can also be made under Profile &amp; password. At least one active administrator must always remain.</InfoNote>}
      </div>
    </Modal>
  );
}

function UsersSection() {
  const toast = useToast();
  const { isAdmin, user: me, passwordPolicy } = useAuth();
  const usersApi = useApi((signal) => api("/users", { signal }), [], { enabled: isAdmin, intervalMs: 30000 });
  const users: UserRow[] = asArray<UserRow>(usersApi.data?.items);
  const [modal, setModal] = useState<{ open: boolean; target: UserRow | null }>({ open: false, target: null });
  const [togglingId, setTogglingId] = useState<number | null>(null);

  if (!isAdmin) {
    return (
      <Panel title={<span className="flex items-center gap-2"><Users size={16} className="text-accent" /> User management</span>} bodyClassName="p-0">
        <EmptyState icon={Lock} title="Administrator access required">
          User accounts, roles and password resets are managed by administrators. Your own details and password can be changed in the <strong>Profile &amp; password</strong> tab. Your password policy: {passwordPolicy.requirements.join(" · ")}.
        </EmptyState>
      </Panel>
    );
  }

  async function toggleActive(target: UserRow, next: boolean) {
    setTogglingId(target.id);
    try {
      await api(`/users/${target.id}`, { method: "PATCH", body: { is_active: next } });
      toast.success(`User “${target.username}” ${next ? "reactivated" : "deactivated"}.`);
      usersApi.reload();
    } catch (err) {
      toast.error(errorMessage(err));
    } finally {
      setTogglingId(null);
    }
  }

  const activeAdmins = users.filter((u) => u.role === "admin" && u.is_active).length;
  const activeCount = users.filter((u) => u.is_active).length;

  return (
    <div className="space-y-4">
      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <Users size={16} className="text-accent" /> User accounts
            <Chip>{fmtNum(users.length)} total</Chip>
            <Chip>{fmtNum(activeCount)} active</Chip>
            <Chip>{fmtNum(activeAdmins)} active admin{activeAdmins === 1 ? "" : "s"}</Chip>
          </span>
        }
        subtitle="Roles: administrators manage the system; analysts investigate alerts and incidents and run detection. Deactivating an account blocks new sign-ins, but already-issued tokens stay valid until they expire."
        actions={
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-sm" onClick={usersApi.reload} disabled={usersApi.loading}>
              <RefreshCw size={13} className={usersApi.loading ? "animate-spin" : ""} /> Refresh
            </button>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => setModal({ open: true, target: null })}>
              <Plus size={13} /> Create user
            </button>
          </div>
        }
        bodyClassName="p-0"
      >
        {usersApi.error && !usersApi.data && (
          <div className="p-4">
            <ErrorBox message={usersApi.error} onRetry={usersApi.reload} />
          </div>
        )}
        {usersApi.loading && !usersApi.data && <Loading label="Loading users…" />}
        {users.length > 0 && (
          <div className="table-wrap">
            <table className="tbl">
              <thead>
                <tr>
                  <th>User</th>
                  <th>Role</th>
                  <th>Active</th>
                  <th>Email</th>
                  <th>Created</th>
                  <th>Last sign-in</th>
                  <th className="text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => {
                  const self = me?.id === u.id;
                  return (
                    <tr key={u.id}>
                      <td>
                        <div className="flex items-center gap-1.5 font-medium text-ink">
                          {u.username}
                          {self && <Chip>you</Chip>}
                        </div>
                        <div className="text-[11px] text-muted">{u.full_name || "—"}</div>
                      </td>
                      <td>
                        <Chip tone={u.role === "admin" ? "border-accent/40 bg-accent/10 text-accent" : "border-line bg-raised text-muted"}>
                          {u.role === "admin" ? <ShieldCheck size={11} /> : <UserCog size={11} />}
                          {u.role === "admin" ? "Administrator" : "Security analyst"}
                        </Chip>
                      </td>
                      <td>
                        <div className="flex items-center gap-2">
                          <Toggle
                            checked={Boolean(u.is_active)}
                            onChange={(next) => toggleActive(u, next)}
                            disabled={self || togglingId !== null}
                            label={`${u.is_active ? "Deactivate" : "Activate"} ${u.username}`}
                          />
                          <span className={`text-xs ${u.is_active ? "text-emerald-600 dark:text-emerald-300" : "text-muted"}`}>{u.is_active ? "Active" : "Inactive"}</span>
                        </div>
                      </td>
                      <td className="text-xs">{u.email || <span className="text-muted">—</span>}</td>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(u.created_at)}>
                        {timeAgo(u.created_at)}
                      </td>
                      <td className="whitespace-nowrap text-xs text-muted" title={fmtDateTime(u.last_login_at)}>
                        {u.last_login_at ? timeAgo(u.last_login_at) : "Never"}
                      </td>
                      <td className="text-right">
                        <button type="button" className="btn btn-sm" onClick={() => setModal({ open: true, target: u })}>
                          <Pencil size={12} /> Edit
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <InfoNote>
        Safeguards enforced by the backend: you cannot deactivate your own account, and at least one active administrator must always remain (demoting or deactivating the last active admin is rejected). User creation, role changes, activation changes and password resets are recorded in the audit log. Passwords are stored as bcrypt hashes and never returned by the API.
      </InfoNote>

      <UserModal
        open={modal.open}
        target={modal.target}
        onClose={() => setModal({ open: false, target: null })}
        onSaved={() => {
          setModal({ open: false, target: null });
          usersApi.reload();
        }}
      />
    </div>
  );
}

// ===========================================================================
// System health
// ===========================================================================
function HealthSection() {
  const { isAdmin } = useAuth();
  const sse = useSseVersion(["flows", "alerts", "incidents", "capture", "simulation", "models", "settings", "training", "datasets"], 2500);
  const pollMs = usePollMs(8000, 20000);
  const healthApi = useApi((signal) => api("/system/health", { signal }), [sse], { intervalMs: pollMs });
  const h = healthApi.data;
  if (!h) {
    return (
      <Panel title={<span className="flex items-center gap-2"><Activity size={16} className="text-accent" /> System health</span>}>
        {healthApi.error ? <ErrorBox message={healthApi.error} onRetry={healthApi.reload} /> : <Loading label="Loading system health…" />}
      </Panel>
    );
  }

  const app = asRecord(h.app);
  const db = asRecord(h.database);
  const disk = asRecord(h.disk);
  const security = asRecord(h.security);
  const limits = asRecord(h.limits);
  const model = asRecord(h.model);
  const training = asRecord(h.training);
  const monitoring = asRecord(h.monitoring_mode);
  const sim = asRecord(h.simulation);
  const capture = asRecord(h.capture);
  const preflight = asRecord(capture.preflight);
  const captureSnap = asRecord(capture.status_snapshot);
  const events = asRecord(h.events);
  const runtime = asRecord(h.runtime);
  const counts = asRecord(db.counts);
  const errors: any[] = asArray(h.errors);
  const degraded = h.status !== "ok";

  return (
    <div className="space-y-4">
      {degraded && (
        <InfoNote tone="warn">
          <strong>System status is degraded.</strong> Database check: {String(db.error || "failed")}. Detection and persistence may not work until the database is reachable again.
        </InfoNote>
      )}
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard
          label="System status"
          value={degraded ? "Degraded" : "Healthy"}
          sub={`${String(app.name ?? "NIDS Sentinel")} v${String(app.version ?? "—")} · ${String(app.environment ?? "—")} · server time ${fmtDateTime(h.server_time)}`}
          icon={degraded ? AlertTriangle : CheckCircle2}
          iconClass={degraded ? "text-rose-500" : "text-emerald-500"}
        />
        <StatCard label="Backend uptime" value={fmtUptime(h.uptime_seconds)} sub="Since this API process started" icon={Clock} iconClass="text-accent" />
        <StatCard
          label="Database"
          value={db.ok ? "Connected" : "Error"}
          sub={`${String(db.url_kind ?? "sqlite")} · ${fmtBytes(db.size_bytes)} · ${fmtNum(Number(counts.flows ?? 0))} flows, ${fmtNum(Number(counts.alerts ?? 0))} alerts`}
          icon={Database}
          iconClass={db.ok ? "text-emerald-500" : "text-rose-500"}
        />
        <StatCard
          label="Real-time event stream"
          value={`${fmtNum(Number(events.sse_subscribers ?? 0))} subscriber${Number(events.sse_subscribers ?? 0) === 1 ? "" : "s"}`}
          sub="Authenticated SSE connections currently attached to /api/v1/events"
          icon={Radio}
          iconClass="text-violet-500"
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel
          title={<span className="flex items-center gap-2"><Server size={15} className="text-accent" /> Application &amp; runtime</span>}
          actions={
            <button type="button" className="btn btn-sm" onClick={healthApi.reload} disabled={healthApi.loading}>
              <RefreshCw size={13} className={healthApi.loading ? "animate-spin" : ""} /> Refresh
            </button>
          }
        >
          <KeyValue
            columns={2}
            items={[
              { label: "App", value: `${String(app.name ?? "—")} v${String(app.version ?? "—")}` },
              { label: "Environment", value: String(app.environment ?? "—") },
              { label: "Python", value: String(runtime.python ?? "—") },
              { label: "scikit-learn", value: String(runtime.scikit_learn ?? "—") },
              { label: "Platform", value: <span className="text-xs">{String(runtime.platform ?? "—")}</span> },
              { label: "Server time", value: fmtDateTime(h.server_time) },
            ]}
          />
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><HardDrive size={15} className="text-accent" /> Storage &amp; database</span>}>
          <KeyValue
            columns={2}
            items={[
              { label: "Database type", value: String(db.url_kind ?? "—") },
              { label: "Database file", value: <span className="mono break-all text-xs">{String(db.path ?? "—")}</span> },
              { label: "Database size", value: fmtBytes(db.size_bytes) },
              { label: "Data directory", value: <span className="mono break-all text-xs">{String(disk.path ?? "—")}</span> },
            ]}
          />
          {disk.total_bytes ? (
            <div className="mt-3">
              <div className="mb-1 flex items-center justify-between text-[11px] text-muted">
                <span>Disk usage on the data volume</span>
                <span>
                  {fmtBytes(disk.used_bytes)} used of {fmtBytes(disk.total_bytes)} ({fmtNum(Number(disk.percent_used ?? 0), 1)}%)
                </span>
              </div>
              <MeterBar value={Number(disk.percent_used ?? 0)} max={100} color={Number(disk.percent_used ?? 0) > 90 ? "#fb7185" : "#38bdf8"} label="Disk usage" />
              <div className="mt-1 text-[11px] text-muted">{fmtBytes(disk.free_bytes)} free</div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-muted">Disk usage is unavailable on this host.</p>
          )}
          <div className="mt-3">
            <SectionLabel>Stored records</SectionLabel>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(counts).length === 0 ? (
                <span className="text-xs text-muted">No counts available.</span>
              ) : (
                Object.entries(counts).map(([k, v]) => (
                  <Chip key={k}>
                    {titleCase(k)}: <strong className="text-ink">{typeof v === "number" ? fmtNum(v) : String(v)}</strong>
                  </Chip>
                ))
              )}
            </div>
          </div>
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><ShieldCheck size={15} className="text-emerald-500" /> Security posture</span>}>
          <KeyValue
            columns={2}
            items={[
              { label: "JWT secret", value: <BoolChip value={Boolean(security.jwt_secret_configured)} yes="Configured via env" no="Ephemeral (dev)" /> },
              { label: "Rate limiting", value: <BoolChip value={Boolean(security.rate_limit_enabled)} yes="Enabled" no="Disabled" /> },
              { label: "Bind address", value: <span className="mono">{String(security.host ?? "—")}:{String(security.port ?? "—")}</span> },
              { label: "CORS origins", value: asArray<string>(security.cors_origins).length ? <span className="mono break-all text-xs">{asArray<string>(security.cors_origins).join(", ")}</span> : "none (same-origin only)" },
            ]}
          />
          {!security.jwt_secret_configured && (
            <div className="mt-3">
              <InfoNote tone="warn">
                No persistent JWT secret is configured, so an ephemeral development secret is in use and every backend restart invalidates all sessions. Set <span className="mono">NIDS_JWT_SECRET</span> in <span className="mono">.env</span> before real use.
              </InfoNote>
            </div>
          )}
          <div className="mt-3">
            <SectionLabel>Server-enforced limits (environment)</SectionLabel>
            <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
              {Object.entries(limits).map(([k, v]) => (
                <div key={k} className="rounded-md border border-line bg-panel2 px-2.5 py-1.5">
                  <div className="text-[10px] uppercase tracking-wide text-muted">{titleCase(k)}</div>
                  <div className="font-semibold tabular-nums text-ink">{typeof v === "number" ? fmtNum(v) : String(v)}</div>
                </div>
              ))}
            </div>
          </div>
        </Panel>

        <Panel title={<span className="flex items-center gap-2"><Activity size={15} className="text-accent" /> Detection pipeline state</span>}>
          <KeyValue
            columns={2}
            items={[
              { label: "Active model", value: model.available ? `${String(model.label ?? model.name ?? model.id)}${model.is_synthetic ? " (synthetic-trained)" : ""}` : model.error ? `Error: ${String(model.error)}` : "None — rules/anomaly only" },
              { label: "Training", value: training.running ? `Running${training.run_id ? ` (${String(training.run_id)})` : ""}` : "Idle" },
              {
                label: "Monitoring mode",
                value: (
                  <span className="flex flex-wrap items-center gap-1.5">
                    <Chip tone={monitoring.mode === "live" ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300" : monitoring.mode === "synthetic" ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300" : "border-line bg-raised text-muted"}>
                      {titleCase(String(monitoring.mode ?? "idle"))}
                    </Chip>
                    <span className="text-xs text-muted">{String(monitoring.label ?? "")}</span>
                  </span>
                ),
              },
              {
                label: "Simulation",
                value: sim.active ? `Active${sim.scenario ? ` · ${String(sim.scenario)}` : ""}${sim.mode ? ` (${String(sim.mode)})` : ""}` : "Idle",
              },
              {
                label: "Live capture",
                value: (
                  <span className="flex flex-wrap items-center gap-1.5">
                    <Chip>{titleCase(String(captureSnap.status ?? "idle"))}</Chip>
                    <BoolChip value={Boolean(preflight.available)} yes="Environment ready" no="Unavailable on host" />
                  </span>
                ),
              },
              { label: "Capture disabled in settings", value: <BoolChip value={!preflight.enabled_in_settings} yes="Yes (default)" no="No — enabled" /> },
            ]}
          />
          {!preflight.available && preflight.reason && (
            <p className="mt-3 rounded-lg border border-line bg-panel2 px-3 py-2 text-[11px] leading-relaxed text-muted">
              <strong className="text-ink">Live capture preflight:</strong> {String(preflight.reason)}
            </p>
          )}
        </Panel>
      </div>

      <Panel
        title={
          <span className="flex flex-wrap items-center gap-2">
            <AlertTriangle size={15} className={errors.length ? "text-rose-500" : "text-muted"} /> Recent backend errors
            <Chip>{fmtNum(errors.length)} recorded</Chip>
          </span>
        }
        subtitle="In-memory ring buffer of unexpected backend errors since this process started (most recent 10 shown here). Expected validation and permission errors are not recorded."
        bodyClassName="p-0"
      >
        {errors.length === 0 ? (
          <EmptyState icon={CheckCircle2} title="No unexpected backend errors">
            Nothing unhandled has failed in this backend process. If something does, it appears here for administrators and in the System Logs page.
          </EmptyState>
        ) : (
          <ul className="divide-y divide-line/60">
            {errors.map((e: any, i: number) => (
              <li key={i} className="flex items-start gap-3 px-4 py-3">
                <AlertTriangle size={14} className="mt-0.5 shrink-0 text-rose-500" />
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
        {!isAdmin && errors.length > 0 && (
          <div className="border-t border-line px-4 py-2.5 text-[11px] text-muted">Full error logs are also available to administrators in System Logs → Server errors.</div>
        )}
      </Panel>

      <p className="text-[11px] leading-relaxed text-muted">
        Health data is read from the running backend via <span className="mono">GET /api/v1/system/health</span> and refreshes automatically every {pollMs >= 1000 ? `${Math.round(pollMs / 1000)}s` : `${pollMs}ms`} (faster when real-time events arrive). GPU acceleration is not used: all inference runs on CPU.
      </p>
    </div>
  );
}

// ===========================================================================
// Profile & password
// ===========================================================================
function ProfileSection() {
  const toast = useToast();
  const { user, refreshUser, passwordPolicy, isAdmin } = useAuth();
  const [profile, setProfile] = useState({ full_name: user?.full_name ?? "", email: user?.email ?? "" });
  const [profileError, setProfileError] = useState<string | null>(null);
  const [savingProfile, setSavingProfile] = useState(false);

  const [pw, setPw] = useState({ current: "", next: "", confirm: "" });
  const [pwError, setPwError] = useState<string | null>(null);
  const [savingPw, setSavingPw] = useState(false);

  useEffect(() => {
    setProfile({ full_name: user?.full_name ?? "", email: user?.email ?? "" });
  }, [user?.full_name, user?.email]);

  const profileDirty = profile.full_name.trim() !== (user?.full_name ?? "") || profile.email.trim() !== (user?.email ?? "");

  async function saveProfile() {
    setProfileError(null);
    const email = profile.email.trim();
    if (email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      setProfileError("Enter a valid email address, or leave the field blank.");
      return;
    }
    setSavingProfile(true);
    try {
      await api("/auth/me", { method: "PATCH", body: { full_name: profile.full_name.trim() || null, email: email || null } });
      await refreshUser();
      toast.success("Profile updated.");
    } catch (err) {
      setProfileError(errorMessage(err));
    } finally {
      setSavingProfile(false);
    }
  }

  async function changePassword() {
    setPwError(null);
    if (!pw.current) {
      setPwError("Enter your current password.");
      return;
    }
    const issue = passwordIssue(pw.next, passwordPolicy);
    if (issue) {
      setPwError(issue);
      return;
    }
    if (pw.next !== pw.confirm) {
      setPwError("New password and confirmation do not match.");
      return;
    }
    if (pw.next === pw.current) {
      setPwError("New password must be different from the current password.");
      return;
    }
    setSavingPw(true);
    try {
      const resp = await api("/auth/change-password", { method: "POST", body: { current_password: pw.current, new_password: pw.next } });
      toast.success(resp.message || "Password changed.");
      setPw({ current: "", next: "", confirm: "" });
    } catch (err) {
      setPwError(errorMessage(err));
    } finally {
      setSavingPw(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-2">
        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              <UserCog size={16} className="text-accent" /> Profile
            </span>
          }
          subtitle="Your display name and contact email. These are shown in the top bar and recorded alongside your audit actions."
        >
          {profileError && <ErrorBox message={profileError} />}
          <div className="space-y-3">
            <KeyValue
              columns={2}
              items={[
                { label: "Username", value: <span className="mono">{user?.username}</span> },
                { label: "Role", value: <Chip tone="border-accent/40 bg-accent/10 text-accent">{isAdmin ? "Administrator" : "Security analyst"}</Chip> },
                { label: "Account created", value: fmtDateTime(user?.created_at) },
                { label: "Last sign-in", value: fmtDateTime(user?.last_login_at) },
              ]}
            />
            <Field label="Full name" htmlFor="profile-fullname" hint="Optional, up to 120 characters.">
              <input id="profile-fullname" className="input" maxLength={120} value={profile.full_name} onChange={(e) => setProfile({ ...profile, full_name: e.target.value })} disabled={savingProfile} />
            </Field>
            <Field label="Email" htmlFor="profile-email" hint="Optional, up to 255 characters. Stored locally; nothing is sent externally.">
              <input id="profile-email" className="input" type="email" maxLength={255} value={profile.email} onChange={(e) => setProfile({ ...profile, email: e.target.value })} disabled={savingProfile} />
            </Field>
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className="btn btn-primary" onClick={saveProfile} disabled={!profileDirty || savingProfile}>
                {savingProfile ? <Loader2 size={15} className="animate-spin" /> : <Save size={15} />} Save profile
              </button>
              {profileDirty && <Chip tone="border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300">Unsaved changes</Chip>}
            </div>
          </div>
        </Panel>

        <Panel
          title={
            <span className="flex flex-wrap items-center gap-2">
              <KeyRound size={16} className="text-accent" /> Change password
            </span>
          }
          subtitle="Passwords are hashed with bcrypt. Previously issued access tokens stay valid until they expire, so sign out of shared browsers when you are done."
        >
          {pwError && <ErrorBox message={pwError} />}
          <div className="space-y-3">
            <Field label="Current password" htmlFor="pw-current">
              <input id="pw-current" className="input" type="password" value={pw.current} onChange={(e) => setPw({ ...pw, current: e.target.value })} disabled={savingPw} autoComplete="current-password" />
            </Field>
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="New password" htmlFor="pw-next">
                <input id="pw-next" className="input" type="password" value={pw.next} onChange={(e) => setPw({ ...pw, next: e.target.value })} disabled={savingPw} autoComplete="new-password" />
              </Field>
              <Field label="Confirm new password" htmlFor="pw-confirm">
                <input id="pw-confirm" className="input" type="password" value={pw.confirm} onChange={(e) => setPw({ ...pw, confirm: e.target.value })} disabled={savingPw} autoComplete="new-password" />
              </Field>
            </div>
            <div className="rounded-lg border border-line bg-panel2 px-3 py-2.5">
              <SectionLabel>Password policy</SectionLabel>
              <ul className="list-disc space-y-0.5 pl-4 text-[11px] leading-relaxed text-muted">
                {passwordPolicy.requirements.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
                {passwordPolicy.max_bytes && <li>At most {passwordPolicy.max_bytes} bytes (bcrypt limit)</li>}
                <li>Must be different from the current password</li>
              </ul>
            </div>
            <button type="button" className="btn btn-primary" onClick={changePassword} disabled={savingPw || !pw.current || !pw.next || !pw.confirm}>
              {savingPw ? <Loader2 size={15} className="animate-spin" /> : <KeyRound size={15} />} {savingPw ? "Changing password…" : "Change password"}
            </button>
          </div>
        </Panel>
      </div>

      <InfoNote>
        Sessions are stateless JWTs stored in this browser's local storage and sent as a bearer token (and as the query token for the event stream). Signing out removes the token from this browser. Deactivating an account or changing a password does not revoke tokens that were already issued; they expire when the configured token lifetime elapses.
      </InfoNote>
    </div>
  );
}

// ===========================================================================
// Page shell
// ===========================================================================
export function SettingsPage() {
  const { isAdmin } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();
  const requested = searchParams.get("tab");
  const tab: SettingsTab = requested && (TABS as readonly string[]).includes(requested) ? (requested as SettingsTab) : "scoring";

  function setTab(next: SettingsTab) {
    const sp = new URLSearchParams(searchParams);
    if (next === "scoring") sp.delete("tab");
    else sp.set("tab", next);
    setSearchParams(sp, { replace: true });
  }

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold text-ink">Settings</h1>
        <p className="mt-1 max-w-4xl text-sm text-muted">
          Configure scoring, defensive rules, live capture permissions, data retention, user accounts and inspect system health. Everything is stored locally in SQLite; secrets and hard limits come from environment variables.
        </p>
      </div>

      {!isAdmin && (
        <InfoNote tone="warn">
          You are signed in as an analyst. Operational settings are read-only; changes require an administrator. You can still manage your own profile and password.
        </InfoNote>
      )}

      <Tabs
        value={tab}
        onChange={setTab}
        tabs={[
          { key: "scoring", label: <span className="inline-flex items-center gap-1.5"><SlidersHorizontal size={13} /> Risk &amp; scoring</span> },
          { key: "rules", label: <span className="inline-flex items-center gap-1.5"><Shield size={13} /> Detection rules</span> },
          { key: "capture", label: <span className="inline-flex items-center gap-1.5"><Radio size={13} /> Live capture</span> },
          { key: "retention", label: <span className="inline-flex items-center gap-1.5"><Clock size={13} /> Retention</span> },
          { key: "users", label: <span className="inline-flex items-center gap-1.5"><Users size={13} /> Users{!isAdmin && <Lock size={11} />}</span> },
          { key: "health", label: <span className="inline-flex items-center gap-1.5"><Activity size={13} /> System health</span> },
          { key: "profile", label: <span className="inline-flex items-center gap-1.5"><UserCog size={13} /> Profile &amp; password</span> },
        ]}
      />

      {tab === "scoring" && <ScoringSection />}
      {tab === "rules" && <RulesSection />}
      {tab === "capture" && <CaptureSection />}
      {tab === "retention" && <RetentionSection />}
      {tab === "users" && <UsersSection />}
      {tab === "health" && <HealthSection />}
      {tab === "profile" && <ProfileSection />}

      {tab === "scoring" && (
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted">
          <Cpu size={12} /> Detection runs in-process on CPU using scikit-learn models bundled with the active model artifact.
          <span className="inline-flex items-center gap-1"><ShieldCheck size={12} /> Admin-only tabs are enforced by the backend, not just hidden in the UI.</span>
        </div>
      )}
    </div>
  );
}
