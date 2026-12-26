import { useMemo, useState, type FormEvent } from "react";
import {
  Activity,
  BrainCircuit,
  CheckCircle2,
  Circle,
  Eye,
  EyeOff,
  FileText,
  Loader2,
  Lock,
  RefreshCw,
  ServerCrash,
  Shield,
  ShieldAlert,
  WifiOff,
} from "lucide-react";
import { ApiError, api, errorMessage } from "../lib/api";
import { useAuth, type User } from "../context/AuthContext";
import { ErrorBox, Field } from "../components/ui";

const FEATURES = [
  { icon: Activity, title: "Detect", text: "Hybrid detection: supervised Random Forest / Logistic Regression, Isolation Forest anomaly scoring and configurable defensive rules." },
  { icon: BrainCircuit, title: "Analyze", text: "Every verdict carries stored evidence, risk breakdown and local feature contributions you can inspect." },
  { icon: ShieldAlert, title: "Explain", text: "Deterministic evidence summaries, MITRE ATT&CK context and investigation steps — no fabricated telemetry." },
  { icon: FileText, title: "Respond", text: "Triage alerts, manage incidents with notes and timelines, and export PDF/CSV reports from persisted data." },
];

function BrandPanel() {
  return (
    <div className="hidden flex-col justify-between rounded-2xl border border-line bg-gradient-to-br from-panel via-panel to-panel2 p-8 lg:flex">
      <div>
        <div className="flex items-center gap-3">
          <div className="grid h-11 w-11 place-items-center rounded-xl bg-gradient-to-br from-sky-500 to-emerald-500 text-slate-950 shadow-lg shadow-sky-500/20">
            <Shield size={23} strokeWidth={2.4} />
          </div>
          <div>
            <div className="text-lg font-bold tracking-wide text-ink">NIDS SENTINEL</div>
            <div className="text-[11px] font-medium uppercase tracking-[0.18em] text-muted">Detect. Analyze. Explain. Respond.</div>
          </div>
        </div>
        <p className="mt-6 max-w-md text-sm leading-relaxed text-ink/80">
          An AI-powered network intrusion detection and threat intelligence workspace. Runs entirely on this machine — no paid APIs, no cloud services, no telemetry leaves your host.
        </p>
        <div className="mt-8 space-y-4">
          {FEATURES.map((f) => (
            <div key={f.title} className="flex items-start gap-3">
              <div className="mt-0.5 rounded-lg border border-line bg-raised p-2 text-accent">
                <f.icon size={16} />
              </div>
              <div>
                <div className="text-sm font-semibold text-ink">{f.title}</div>
                <div className="mt-0.5 text-xs leading-relaxed text-muted">{f.text}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="mt-8 rounded-lg border border-line bg-app/50 px-3 py-2.5 text-[11px] leading-relaxed text-muted">
        Data sources are always labelled: synthetic simulation, uploaded dataset analysis, offline PCAP analysis and authorized passive live capture. Synthetic results never stand in for real-world performance.
      </div>
    </div>
  );
}

export function AuthPage() {
  const { status, backendError, passwordPolicy, authenticate, retry } = useAuth();
  const [username, setUsername] = useState("");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isSetup = status === "setup";
  const checks = useMemo(() => {
    const minLength = passwordPolicy.min_length || 10;
    return [
      { label: `At least ${minLength} characters`, ok: password.length >= minLength },
      { label: "At least one lowercase letter", ok: /[a-z]/.test(password) },
      { label: "At least one uppercase letter", ok: /[A-Z]/.test(password) },
      { label: "At least one digit", ok: /\d/.test(password) },
      { label: "Passwords match", ok: password.length > 0 && password === confirm },
    ];
  }, [password, confirm, passwordPolicy.min_length]);
  const allChecksOk = checks.every((c) => c.ok);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    if (busy) return;
    setError(null);
    if (isSetup) {
      if (!allChecksOk) {
        setError("Password does not meet the policy requirements yet.");
        return;
      }
    }
    setBusy(true);
    try {
      let resp: { access_token: string; user: User };
      if (isSetup) {
        resp = await api("/auth/setup", {
          method: "POST",
          anonymous: true,
          body: {
            username: username.trim(),
            password,
            full_name: fullName.trim() || null,
            email: email.trim() || null,
          },
        });
      } else {
        resp = await api("/auth/login", {
          method: "POST",
          anonymous: true,
          body: { username: username.trim(), password },
        });
      }
      authenticate(resp.access_token, resp.user);
    } catch (err) {
      if (err instanceof ApiError && err.errors.length > 1) {
        setError(err.errors.map((x) => `${x.field}: ${x.message}`).join(" · "));
      } else {
        setError(errorMessage(err));
      }
    } finally {
      setBusy(false);
    }
  }

  if (status === "loading") {
    return (
      <div className="grid min-h-screen place-items-center bg-app">
        <div className="flex items-center gap-2 text-sm text-muted">
          <Loader2 size={16} className="animate-spin" /> Checking backend…
        </div>
      </div>
    );
  }

  if (status === "offline") {
    return (
      <div className="grid min-h-screen place-items-center bg-app p-4">
        <div className="panel w-full max-w-md p-6 text-center">
          <div className="mx-auto mb-3 grid h-12 w-12 place-items-center rounded-full border border-rose-500/40 bg-rose-500/10 text-rose-500">
            <ServerCrash size={22} />
          </div>
          <h1 className="text-lg font-semibold text-ink">Backend unreachable</h1>
          <p className="mt-1 text-sm leading-relaxed text-muted">
            NIDS Sentinel could not reach its local API. Start the backend on <span className="mono">http://127.0.0.1:8000</span> (run{" "}
            <span className="mono">.\start.ps1</span> from the project root) and try again.
          </p>
          {backendError && <ErrorBox className="mt-4 text-left" message={backendError} />}
          <button type="button" className="btn btn-primary mt-4" onClick={retry}>
            <RefreshCw size={15} /> Retry connection
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-app p-4 sm:p-6 lg:p-8">
      <div className="mx-auto grid min-h-[calc(100vh-4rem)] w-full max-w-5xl items-stretch gap-6 lg:grid-cols-[1.05fr_1fr]">
        <BrandPanel />
        <div className="flex flex-col justify-center">
          <div className="panel w-full p-6 sm:p-8">
            <div className="mb-5 flex items-center gap-3 lg:hidden">
              <div className="grid h-9 w-9 place-items-center rounded-lg bg-gradient-to-br from-sky-500 to-emerald-500 text-slate-950">
                <Shield size={19} strokeWidth={2.4} />
              </div>
              <div>
                <div className="text-sm font-bold tracking-wide text-ink">NIDS SENTINEL</div>
                <div className="text-[10px] font-medium uppercase tracking-wider text-muted">Detect. Analyze. Explain. Respond.</div>
              </div>
            </div>

            <h1 className="text-xl font-semibold text-ink">{isSetup ? "Create the administrator account" : "Sign in to the SOC console"}</h1>
            <p className="mt-1 text-sm leading-relaxed text-muted">
              {isSetup
                ? "This is a first-run setup. The account you create now is the local administrator; you can add analyst accounts later in Settings."
                : "Use your local NIDS Sentinel credentials. Sessions expire automatically."}
            </p>

            {isSetup && (
              <div className="mt-4 rounded-lg border border-line bg-panel2 p-3 text-xs leading-relaxed text-muted">
                <div className="flex items-center gap-1.5 font-semibold text-ink">
                  <Lock size={13} className="text-accent" /> Before you start
                </div>
                <ul className="mt-1.5 list-disc space-y-1 pl-4">
                  <li>No default credentials ship with this application — the first account is created here.</li>
                  <li>After setup, upload or generate a dataset and train a model in Model Intelligence to enable supervised detection.</li>
                </ul>
              </div>
            )}

            {error && <ErrorBox className="mt-4" message={error} />}

            <form className="mt-5 space-y-4" onSubmit={onSubmit}>
              <Field label="Username" htmlFor="auth-username" hint={isSetup ? "3–32 characters: letters, digits, dot, dash or underscore." : undefined}>
                <input
                  id="auth-username"
                  className="input"
                  autoComplete="username"
                  autoFocus
                  required
                  minLength={isSetup ? 3 : 1}
                  maxLength={isSetup ? 32 : 64}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder={isSetup ? "e.g. socadmin" : "username"}
                />
              </Field>

              {isSetup && (
                <div className="grid gap-4 sm:grid-cols-2">
                  <Field label="Full name (optional)" htmlFor="auth-fullname">
                    <input id="auth-fullname" className="input" maxLength={120} value={fullName} onChange={(e) => setFullName(e.target.value)} placeholder="Security Administrator" />
                  </Field>
                  <Field label="Email (optional)" htmlFor="auth-email">
                    <input id="auth-email" className="input" type="email" maxLength={255} value={email} onChange={(e) => setEmail(e.target.value)} placeholder="admin@example.local" />
                  </Field>
                </div>
              )}

              <Field label="Password" htmlFor="auth-password">
                <div className="relative">
                  <input
                    id="auth-password"
                    className="input pr-10"
                    type={showPassword ? "text" : "password"}
                    autoComplete={isSetup ? "new-password" : "current-password"}
                    required
                    maxLength={isSetup ? 128 : 256}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder={isSetup ? "Create a strong password" : "password"}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((s) => !s)}
                    className="absolute inset-y-0 right-0 grid w-10 place-items-center text-muted hover:text-ink"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                    tabIndex={-1}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </Field>

              {isSetup && (
                <>
                  <Field label="Confirm password" htmlFor="auth-confirm">
                    <input
                      id="auth-confirm"
                      className="input"
                      type={showPassword ? "text" : "password"}
                      autoComplete="new-password"
                      required
                      maxLength={128}
                      value={confirm}
                      onChange={(e) => setConfirm(e.target.value)}
                      placeholder="Repeat the password"
                    />
                  </Field>
                  <ul className="grid gap-1.5 rounded-lg border border-line bg-panel2 p-3 text-xs sm:grid-cols-2">
                    {checks.map((c) => (
                      <li key={c.label} className={c.ok ? "flex items-center gap-1.5 text-emerald-700 dark:text-emerald-300" : "flex items-center gap-1.5 text-muted"}>
                        {c.ok ? <CheckCircle2 size={13} /> : <Circle size={13} />} {c.label}
                      </li>
                    ))}
                  </ul>
                </>
              )}

              <button type="submit" className="btn btn-primary w-full py-2" disabled={busy || (isSetup && !allChecksOk)}>
                {busy ? <Loader2 size={15} className="animate-spin" /> : isSetup ? <Shield size={15} /> : <Lock size={15} />}
                {isSetup ? "Create administrator account" : "Sign in"}
              </button>
            </form>

            <div className="mt-5 flex items-start gap-2 text-[11px] leading-relaxed text-muted">
              <WifiOff size={13} className="mt-0.5 shrink-0" />
              <span>Local-only by default: the API binds to 127.0.0.1. Passwords are hashed with bcrypt; sessions use signed JWT tokens stored in this browser.</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
