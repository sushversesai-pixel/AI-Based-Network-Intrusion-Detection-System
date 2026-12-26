import { useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  Bell,
  BrainCircuit,
  ChevronDown,
  CircleDot,
  Database,
  FileText,
  FlaskConical,
  FolderKanban,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  ScrollText,
  Settings as SettingsIcon,
  Shield,
  ShieldAlert,
  Sun,
  UserRound,
  WifiOff,
  X,
} from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/hooks";
import { asArray, asRecord, fmtNum, severityTone, timeAgo } from "../lib/format";
import { useAuth } from "../context/AuthContext";
import { useTheme } from "../context/ThemeContext";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { Chip, cx, SeverityBadge } from "./ui";

interface NavItem {
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
  end?: boolean;
  badge?: "alerts" | "incidents";
}

const NAV: NavItem[] = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/traffic", label: "Traffic Monitor", icon: Activity },
  { to: "/alerts", label: "Threat Detection", icon: ShieldAlert, badge: "alerts" },
  { to: "/incidents", label: "Incident Center", icon: FolderKanban, badge: "incidents" },
  { to: "/topology", label: "Network Topology", icon: Network },
  { to: "/simulation", label: "Simulation Lab", icon: FlaskConical },
  { to: "/models", label: "Model Intelligence", icon: BrainCircuit },
  { to: "/datasets", label: "Dataset Manager", icon: Database },
  { to: "/reports", label: "Reports", icon: FileText },
  { to: "/logs", label: "System Logs", icon: ScrollText },
  { to: "/settings", label: "Settings", icon: SettingsIcon },
];

function pageTitle(pathname: string): string {
  if (pathname.startsWith("/alerts/")) return "Alert detail";
  if (pathname.startsWith("/incidents/")) return "Incident detail";
  if (pathname.startsWith("/flows/")) return "Flow inspector";
  const item = NAV.find((n) => (n.end ? pathname === n.to : pathname === n.to || pathname.startsWith(`${n.to}/`)));
  return item?.label ?? "NIDS Sentinel";
}

function useClickOutside(onOutside: () => void) {
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onOutside();
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [onOutside]);
  return ref;
}

function readCollapsed(): boolean {
  try {
    return localStorage.getItem("nids_sidebar_collapsed") === "1";
  } catch {
    return false;
  }
}

export function Layout() {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { theme, toggleTheme } = useTheme();
  const [collapsed, setCollapsed] = useState<boolean>(readCollapsed);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [menu, setMenu] = useState<"notif" | "profile" | null>(null);

  const menuRef = useClickOutside(() => setMenu(null));

  useEffect(() => {
    setMobileOpen(false);
    setMenu(null);
  }, [location.pathname]);

  useEffect(() => {
    try {
      localStorage.setItem("nids_sidebar_collapsed", collapsed ? "1" : "0");
    } catch {
      /* ignore */
    }
  }, [collapsed]);

  const { data: health, error: healthError } = useApi(
    (signal) => api("/health", { signal, anonymous: true }),
    [],
    { intervalMs: 20000 },
  );
  const { data: meta } = useApi((signal) => api("/meta", { signal, anonymous: true }), [], { intervalMs: 0 });
  const isPublicDemo = Boolean((meta as any)?.public_demo);
  const sseVersion = useSseVersion(["flows", "alerts", "incidents", "simulation", "capture", "models", "settings", "training", "datasets"]);
  const pollMs = usePollMs(8000, 45000);
  const { data: overview } = useApi((signal) => api("/dashboard/overview", { signal }), [sseVersion], { intervalMs: pollMs });

  const online = !healthError && health?.status === "ok";
  const mode = asRecord(overview?.monitoring_mode);
  const modeKey = String(mode.mode ?? "idle");
  const model = asRecord(overview?.model);
  const alerts = asRecord(overview?.alerts);
  const incidents = asRecord(overview?.incidents);
  const recentAlerts: any[] = asArray(overview?.recent_alerts);
  const openAlerts = Number(alerts.open_total ?? 0);
  const openIncidents = Number(incidents.open_total ?? 0);
  const newAlerts24h = Number(alerts.new_24h ?? 0);

  const badgeValue = (kind: NavItem["badge"]): number => (kind === "alerts" ? openAlerts : kind === "incidents" ? openIncidents : 0);
  const initials = (user?.full_name || user?.username || "?").trim().slice(0, 2).toUpperCase();

  const modeTone =
    modeKey === "live"
      ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
      : modeKey === "synthetic"
        ? "border-violet-500/40 bg-violet-500/10 text-violet-700 dark:text-violet-300"
        : "border-line bg-raised text-muted";
  const ModeIcon = modeKey === "live" ? Radio : modeKey === "synthetic" ? FlaskConical : CircleDot;
  const modeShort = modeKey === "live" ? "Live capture" : modeKey === "synthetic" ? "Synthetic" : "Idle";

  return (
    <div className="flex h-screen overflow-hidden bg-app text-ink">
      {mobileOpen && (
        <div className="fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-sm lg:hidden" onClick={() => setMobileOpen(false)} aria-hidden="true" />
      )}

      <aside
        className={cx(
          "fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line bg-panel transition-transform duration-200 lg:static lg:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full",
          collapsed ? "lg:w-[72px]" : "lg:w-64",
        )}
        aria-label="Primary navigation"
      >
        <div className={cx("flex h-14 items-center gap-2.5 border-b border-line px-3", collapsed && "lg:justify-center lg:px-2")}>
          <div className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-gradient-to-br from-sky-500 to-emerald-500 text-slate-950 shadow-lg shadow-sky-500/20">
            <Shield size={19} strokeWidth={2.4} />
          </div>
          <div className={cx("min-w-0", collapsed && "lg:hidden")}>
            <div className="truncate text-sm font-bold tracking-wide text-ink">NIDS SENTINEL</div>
            <div className="truncate text-[10px] font-medium uppercase tracking-wider text-muted">Detect. Analyze. Explain. Respond.</div>
          </div>
          <button type="button" className="btn btn-ghost btn-sm ml-auto lg:hidden" onClick={() => setMobileOpen(false)} aria-label="Close navigation">
            <X size={16} />
          </button>
        </div>

        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2 py-3">
          {NAV.map((item) => {
            const Icon = item.icon;
            const count = badgeValue(item.badge);
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                title={collapsed ? item.label : undefined}
                className={({ isActive }) =>
                  cx(
                    "flex items-center gap-3 rounded-lg border px-2.5 py-2 text-sm font-medium transition-colors",
                    collapsed && "lg:justify-center lg:px-2",
                    isActive
                      ? "border-accent/25 bg-accent/10 text-accent"
                      : "border-transparent text-muted hover:bg-raised hover:text-ink",
                  )
                }
              >
                <Icon size={17} className="shrink-0" />
                <span className={cx("min-w-0 flex-1 truncate", collapsed && "lg:hidden")}>{item.label}</span>
                {item.badge && count > 0 && (
                  <span
                    className={cx(
                      "rounded-full border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 text-[10px] font-semibold leading-none tabular-nums text-rose-700 dark:text-rose-300",
                      collapsed && "lg:hidden",
                    )}
                  >
                    {count > 999 ? "999+" : count}
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-line p-2">
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            className={cx("btn btn-ghost btn-sm hidden w-full lg:flex", collapsed ? "justify-center" : "justify-start")}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
            {!collapsed && <span>Collapse sidebar</span>}
          </button>
          <div className={cx("px-2 pt-1 text-[10px] text-muted", collapsed && "lg:hidden")}>v1.0.0 · local deployment</div>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center gap-2 border-b border-line bg-panel/90 px-3 backdrop-blur lg:px-4">
          <button type="button" className="btn btn-ghost btn-sm lg:hidden" onClick={() => setMobileOpen(true)} aria-label="Open navigation">
            <Menu size={18} />
          </button>
          <h1 className="min-w-0 truncate text-base font-semibold text-ink">{pageTitle(location.pathname)}</h1>

          <div className="ml-auto flex items-center gap-1.5 sm:gap-2" ref={menuRef}>
            {/* Monitoring mode */}
            <Chip tone={modeTone} title={String(mode.label ?? "No data source active")} className="hidden sm:inline-flex">
              <ModeIcon size={11} />
              {modeShort}
            </Chip>

            {/* Backend status */}
            <Chip
              tone={
                online
                  ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
              }
              title={online ? `Backend online · ${health?.app?.name ?? "NIDS Sentinel"} v${health?.app?.version ?? ""}` : "Backend unreachable"}
            >
              {online ? <CircleDot size={11} /> : <WifiOff size={11} />}
              <span className="hidden xl:inline">{online ? "Backend online" : "Backend offline"}</span>
            </Chip>

            {/* Model status */}
            <Link
              to="/models"
              title={model.available ? `Active model: ${model.label ?? model.name}` : model.error ? `Model error: ${model.error}` : "No active model. Train one in Model Intelligence."}
              className={cx(
                "chip transition-colors hover:brightness-110",
                model.available
                  ? "border-sky-500/40 bg-sky-500/10 text-sky-700 dark:text-sky-300"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300",
              )}
            >
              <BrainCircuit size={11} />
              <span className="hidden lg:inline">{model.available ? String(model.algorithm_label ?? model.algorithm ?? "Model active") : "No active model"}</span>
              <span className="lg:hidden">{model.available ? "Model" : "No model"}</span>
            </Link>

            <button type="button" className="btn btn-ghost btn-sm px-2" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}>
              {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
            </button>

            {/* Notifications */}
            <div className="relative">
              <button
                type="button"
                className="btn btn-ghost btn-sm relative px-2"
                onClick={() => setMenu((m) => (m === "notif" ? null : "notif"))}
                aria-label="Notifications"
                aria-haspopup="true"
                aria-expanded={menu === "notif"}
              >
                <Bell size={16} />
                {newAlerts24h > 0 && (
                  <span className="absolute -right-0.5 -top-0.5 grid h-4 min-w-[16px] place-items-center rounded-full bg-rose-500 px-1 text-[9px] font-bold leading-none text-white">
                    {newAlerts24h > 99 ? "99+" : newAlerts24h}
                  </span>
                )}
              </button>
              {menu === "notif" && (
                <div className="panel absolute right-0 top-full z-50 mt-2 w-[min(360px,calc(100vw-1.5rem))] overflow-hidden shadow-xl">
                  <div className="flex items-center justify-between border-b border-line px-3 py-2.5">
                    <span className="text-sm font-semibold text-ink">Recent alerts</span>
                    <span className="text-[11px] text-muted">{newAlerts24h} new in 24h</span>
                  </div>
                  <div className="max-h-80 overflow-y-auto">
                    {recentAlerts.length === 0 ? (
                      <div className="px-3 py-6 text-center text-xs text-muted">No alerts yet. Run a simulation or analyze a dataset to generate real detections.</div>
                    ) : (
                      recentAlerts.map((a) => (
                        <Link
                          key={a.id}
                          to={`/alerts/${a.id}`}
                          onClick={() => setMenu(null)}
                          className="flex items-start gap-2 border-b border-line/60 px-3 py-2.5 transition-colors last:border-b-0 hover:bg-raised/60"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-xs font-semibold text-ink">{a.category}</span>
                              <SeverityBadge severity={a.severity} />
                            </div>
                            <div className="mt-0.5 truncate text-[11px] text-muted">
                              {a.src_ip} → {a.dst_ip}:{a.dst_port} · risk {fmtNum(a.risk_score, 0)}
                            </div>
                            <div className="mt-0.5 text-[10px] text-muted">{timeAgo(a.last_seen_at)}</div>
                          </div>
                          <span className={cx("chip mt-0.5", severityTone(a.severity))}>{fmtNum(a.risk_score, 0)}</span>
                        </Link>
                      ))
                    )}
                  </div>
                  <Link to="/alerts" onClick={() => setMenu(null)} className="block border-t border-line px-3 py-2 text-center text-xs font-medium text-accent hover:bg-raised/60">
                    Open Threat Detection
                  </Link>
                </div>
              )}
            </div>

            {/* Profile */}
            <div className="relative">
              <button
                type="button"
                className="btn btn-ghost btn-sm gap-1.5 px-1.5 sm:px-2"
                onClick={() => setMenu((m) => (m === "profile" ? null : "profile"))}
                aria-label="Account menu"
                aria-haspopup="true"
                aria-expanded={menu === "profile"}
              >
                <span className="grid h-7 w-7 place-items-center rounded-full bg-accent/15 text-[11px] font-bold text-accent">{initials}</span>
                <span className="hidden max-w-[110px] truncate text-xs md:inline">{user?.full_name || user?.username}</span>
                <ChevronDown size={13} className="hidden text-muted sm:inline" />
              </button>
              {menu === "profile" && (
                <div className="panel absolute right-0 top-full z-50 mt-2 w-64 overflow-hidden shadow-xl">
                  <div className="border-b border-line px-3 py-3">
                    <div className="truncate text-sm font-semibold text-ink">{user?.full_name || user?.username}</div>
                    <div className="truncate text-xs text-muted">@{user?.username}{user?.email ? ` · ${user.email}` : ""}</div>
                    <div className="mt-1.5">
                      <Chip tone="border-accent/40 bg-accent/10 text-accent">{user?.role === "admin" ? "Administrator" : "Security analyst"}</Chip>
                    </div>
                  </div>
                  <div className="p-1.5">
                    <button
                      type="button"
                      className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-ink hover:bg-raised"
                      onClick={() => {
                        setMenu(null);
                        navigate("/settings");
                      }}
                    >
                      <UserRound size={15} /> Profile &amp; password
                    </button>
                    <button
                      type="button"
                      className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-rose-600 hover:bg-rose-500/10 dark:text-rose-300"
                      onClick={() => {
                        setMenu(null);
                        logout();
                      }}
                    >
                      <LogOut size={15} /> Sign out
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </header>

        {isPublicDemo && (
          <div className="border-b border-amber-500/40 bg-amber-500/10 px-4 py-2 text-center text-xs font-medium text-amber-800 dark:text-amber-200">
            Public demonstration — synthetic traffic and benchmark results. Live packet capture is available only in authorized local deployments.
          </div>
        )}
        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[1600px] p-4 lg:p-6">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
