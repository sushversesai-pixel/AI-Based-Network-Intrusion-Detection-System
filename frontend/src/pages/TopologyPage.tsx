import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Crosshair, ExternalLink, Info, Network, RefreshCw, Search, ShieldAlert, Waypoints } from "lucide-react";
import { api } from "../lib/api";
import { useApi } from "../lib/hooks";
import { CHART_COLORS, asArray, asRecord, fmtBytes, fmtDateTime, fmtNum, riskColor, sourceLabel, timeAgo } from "../lib/format";
import { usePollMs, useSseVersion } from "../context/EventsContext";
import { Chip, EmptyState, ErrorBox, Field, InfoNote, KeyValue, Loading, Panel, SectionLabel, SeverityBadge, StatCard, VerdictBadge } from "../components/ui";

const W = 1040;
const H = 640;
const PAD = 44;

interface Pos {
  x: number;
  y: number;
  r: number;
}

function hashString(s: string): number {
  let h = 0;
  for (let i = 0; i < s.length; i += 1) h = (h * 31 + s.charCodeAt(i)) | 0;
  return Math.abs(h);
}

function computeLayout(nodes: any[]): Record<string, Pos> {
  const out: Record<string, Pos> = {};
  if (nodes.length === 0) return out;
  const flows = nodes.map((n) => Number(n.flows) || 0);
  const maxFlows = Math.max(1, ...flows);
  const radiusOf = (f: number) => Math.max(7, Math.min(25, 7 + Math.sqrt(f / maxFlows) * 18));

  const internal = nodes.filter((n) => n.role === "internal" || n.private === true);
  const external = nodes.filter((n) => !(n.role === "internal" || n.private === true));

  const placeGroup = (group: any[], side: "left" | "right" | "full") => {
    const n = group.length;
    if (n === 0) return;
    const cols = n <= 8 ? 1 : n <= 24 ? 2 : 3;
    const rows = Math.ceil(n / cols);
    const usableH = H - PAD * 2;
    const rowGap = rows > 1 ? usableH / (rows - 1) : 0;
    group.forEach((node, i) => {
      // Fill column by column so related nodes stack vertically.
      const col = Math.floor(i / rows);
      const row = i % rows;
      let x: number;
      let y: number;
      if (side === "left") {
        x = 110 + col * 95 + (rows - 1 - row) * 6;
        y = PAD + row * rowGap;
      } else if (side === "right") {
        x = W - 110 - col * 95 - (rows - 1 - row) * 6;
        y = PAD + row * rowGap;
      } else {
        const groupW = W - PAD * 2;
        const colGap = cols > 1 ? groupW / (cols - 1) : 0;
        x = cols === 1 ? W / 2 : PAD + col * colGap;
        y = PAD + 20 + (rows > 1 ? (usableH - 40) * (row / (rows - 1)) : usableH / 2);
      }
      out[node.id] = {
        x,
        y,
        r: radiusOf(Number(node.flows) || 0),
      };
    });
  };

  if (internal.length > 0 && external.length > 0) {
    placeGroup(internal, "left");
    placeGroup(external, "right");
  } else if (internal.length > 0) {
    placeGroup(internal, "full");
  } else {
    placeGroup(external, "full");
  }
  return out;
}

function edgePath(a: Pos, b: Pos, bend: number): string {
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2 + bend;
  return `M ${a.x.toFixed(1)} ${a.y.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
}

function edgeColor(edge: any): string {
  if (Number(edge.malicious) > 0) return CHART_COLORS.malicious;
  if (Number(edge.suspicious) > 0) return CHART_COLORS.suspicious;
  return CHART_COLORS.accent;
}

export function TopologyPage() {
  const [hours, setHours] = useState("24");
  const [source, setSource] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [find, setFind] = useState("");
  const sseVersion = useSseVersion(["flows", "simulation", "capture", "analysis"]);
  const pollMs = usePollMs(10000, 60000);

  const { data, error, loading, reload } = useApi(
    (signal) => api("/topology", { signal, params: { hours: Number(hours), source: source || undefined } }),
    [hours, source, sseVersion],
    { intervalMs: pollMs },
  );

  const nodes: any[] = useMemo(() => asArray(data?.nodes), [data]);
  const edges: any[] = useMemo(() => asArray(data?.edges), [data]);
  const stats = asRecord(data?.stats);
  const positions = useMemo(() => computeLayout(nodes), [nodes]);
  const nodeById = useMemo(() => new Map(nodes.map((n) => [String(n.id), n])), [nodes]);
  const selectedNode = selectedId ? nodeById.get(selectedId) : undefined;
  const selectedPos = selectedId ? positions[selectedId] : undefined;

  const connectedEdges = useMemo(() => {
    if (!selectedId) return edges;
    return edges.filter((e) => e.source === selectedId || e.target === selectedId);
  }, [edges, selectedId]);
  const connectedNodeIds = useMemo(() => {
    const set = new Set<string>();
    if (!selectedId) return set;
    set.add(selectedId);
    connectedEdges.forEach((e) => {
      set.add(String(e.source));
      set.add(String(e.target));
    });
    return set;
  }, [connectedEdges, selectedId]);

  const findMatches = useMemo(() => {
    const q = find.trim().toLowerCase();
    if (!q) return [];
    return nodes.filter((n) => String(n.id).toLowerCase().includes(q)).slice(0, 8);
  }, [find, nodes]);

  if (loading && !data) return <Loading label="Building topology from persisted flows…" className="py-24" />;
  if (error && !data) {
    return (
      <div className="space-y-4">
        <ErrorBox message={error} onRetry={reload} />
      </div>
    );
  }
  if (!data) return null;

  const maxEdgeFlows = Math.max(1, ...edges.map((e) => Number(e.flows) || 0));
  const selectedConnections = selectedId ? connectedEdges.slice().sort((a, b) => Number(b.flows) - Number(a.flows) || Number(b.max_risk) - Number(a.max_risk)).slice(0, 12) : [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-ink">Network Topology</h1>
          <p className="mt-1 max-w-3xl text-sm text-muted">
            A communication graph derived only from persisted network flows with real IP endpoints. Node colour reflects the highest risk observed; edge colour reflects the worst verdict on that pair.
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={reload} disabled={loading}>
          <RefreshCw size={13} className={loading ? "animate-spin" : ""} /> Refresh
        </button>
      </div>

      <Panel title="View controls" bodyClassName="p-4">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Field label="Time window" htmlFor="topology-hours">
            <select id="topology-hours" className="input" value={hours} onChange={(e) => { setHours(e.target.value); setSelectedId(null); }}>
              <option value="1">Last 1 hour</option>
              <option value="6">Last 6 hours</option>
              <option value="24">Last 24 hours</option>
              <option value="168">Last 7 days</option>
              <option value="720">Last 30 days</option>
            </select>
          </Field>
          <Field label="Data source" htmlFor="topology-source">
            <select id="topology-source" className="input" value={source} onChange={(e) => { setSource(e.target.value); setSelectedId(null); }}>
              <option value="">All network sources</option>
              {asArray<string>(data.sources).map((s) => (
                <option key={s} value={s}>
                  {sourceLabel(s)}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Find a node" htmlFor="topology-find" className="sm:col-span-2">
            <div className="relative">
              <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
              <input
                id="topology-find"
                className="input pl-8"
                placeholder="Type an IP address to locate and select it…"
                value={find}
                onChange={(e) => setFind(e.target.value)}
              />
              {find.trim() && (
                <div className="panel absolute left-0 right-0 top-full z-30 mt-1 max-h-56 overflow-y-auto p-1 shadow-xl">
                  {findMatches.length === 0 ? (
                    <div className="px-2 py-2 text-xs text-muted">No matching nodes in this window.</div>
                  ) : (
                    findMatches.map((n) => (
                      <button
                        key={n.id}
                        type="button"
                        className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs hover:bg-raised"
                        onClick={() => {
                          setSelectedId(String(n.id));
                          setFind("");
                        }}
                      >
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: riskColor(Number(n.max_risk ?? 0)) }} />
                        <span className="mono">{n.id}</span>
                        <span className="ml-auto text-muted">{n.role}</span>
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>
          </Field>
        </div>
        <p className="mt-3 text-[11px] leading-relaxed text-muted">{String(data.excluded_sources_note ?? "")}</p>
      </Panel>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Visible nodes" value={fmtNum(stats.nodes ?? nodes.length)} sub={`Maximum ${fmtNum(stats.max_nodes)} per view`} icon={Network} iconClass="text-sky-500" />
        <StatCard label="Visible edges" value={fmtNum(stats.edges ?? edges.length)} sub={`Maximum ${fmtNum(stats.max_edges)} per view`} icon={Waypoints} iconClass="text-violet-500" />
        <StatCard label="Flows considered" value={fmtNum(stats.flows_considered ?? 0)} sub={`Window: last ${data.window_hours}h · source: ${data.source_filter ? sourceLabel(data.source_filter) : "all"}`} icon={Crosshair} iconClass="text-emerald-500" />
        <StatCard
          label="Data truncated?"
          value={stats.truncated_flows || stats.truncated_nodes || stats.truncated_edges ? "Yes" : "No"}
          sub={
            stats.truncated_flows || stats.truncated_nodes || stats.truncated_edges
              ? `Flows ${stats.truncated_flows ? "yes" : "no"} · Nodes ${stats.truncated_nodes ? "yes" : "no"} · Edges ${stats.truncated_edges ? "yes" : "no"} — narrow the window or source`
              : "The full window is represented."
          }
          icon={ShieldAlert}
          iconClass={stats.truncated_flows || stats.truncated_nodes || stats.truncated_edges ? "text-amber-500" : "text-slate-400"}
        />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <Panel
          className="xl:col-span-2"
          title="Communication graph"
          subtitle={`${fmtNum(nodes.length)} nodes · ${fmtNum(edges.length)} edges · generated ${fmtDateTime(data.generated_at)}`}
          actions={
            selectedId ? (
              <button type="button" className="btn btn-sm" onClick={() => setSelectedId(null)}>
                Clear selection
              </button>
            ) : undefined
          }
          bodyClassName="p-2 sm:p-3"
        >
          {nodes.length === 0 ? (
            <EmptyState icon={Network} title="No network endpoints in this window">
              Topology is built from persisted flows with real IP addresses (synthetic simulations, synthetic monitoring, live capture). Uploaded CSV datasets have no endpoints and are excluded. Try a wider time window, another source, or run a simulation.
              <div className="mt-3 flex justify-center gap-2">
                <Link to="/simulation" className="btn btn-primary btn-sm">
                  Open Simulation Lab
                </Link>
              </div>
            </EmptyState>
          ) : (
            <div className="overflow-x-auto rounded-lg border border-line bg-app/60">
              <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full min-w-[720px]" role="img" aria-label="Network topology graph">
                <defs>
                  <pattern id="topo-grid" width="32" height="32" patternUnits="userSpaceOnUse">
                    <path d="M 32 0 L 0 0 0 32" fill="none" stroke="rgb(var(--c-line))" strokeOpacity="0.35" strokeWidth="0.6" />
                  </pattern>
                </defs>
                <rect width={W} height={H} fill="url(#topo-grid)" />
                <text x={PAD} y={24} fill="rgb(var(--c-muted))" fontSize="11" fontWeight={600}>
                  INTERNAL / PRIVATE
                </text>
                <text x={W - PAD} y={24} textAnchor="end" fill="rgb(var(--c-muted))" fontSize="11" fontWeight={600}>
                  EXTERNAL / OTHER
                </text>

                {/* Edges */}
                <g>
                  {edges.map((e, i) => {
                    const a = positions[e.source];
                    const b = positions[e.target];
                    if (!a || !b) return null;
                    const bend = ((hashString(String(e.id)) % 9) - 4) * 9;
                    const w = 0.8 + (Number(e.flows) / maxEdgeFlows) * 4.2;
                    const active = !selectedId || connectedNodeIds.has(String(e.source)) || connectedNodeIds.has(String(e.target));
                    const isConnected = selectedId ? connectedNodeIds.has(String(e.source)) && connectedNodeIds.has(String(e.target)) : false;
                    return (
                      <path
                        key={`${e.id}-${i}`}
                        d={edgePath(a, b, bend)}
                        fill="none"
                        stroke={edgeColor(e)}
                        strokeWidth={selectedId && isConnected ? w + 0.8 : w}
                        strokeOpacity={selectedId ? (active ? 0.85 : 0.07) : Math.max(0.18, Math.min(0.7, 0.22 + (Number(e.flows) / maxEdgeFlows) * 0.5))}
                        strokeLinecap="round"
                      />
                    );
                  })}
                </g>

                {/* Nodes */}
                <g>
                  {nodes.map((n) => {
                    const p = positions[n.id];
                    if (!p) return null;
                    const risk = Number(n.max_risk ?? 0);
                    const color = riskColor(risk);
                    const isSelected = selectedId === n.id;
                    const dimmed = selectedId !== null && !connectedNodeIds.has(String(n.id));
                    const flagged = Number(n.malicious) + Number(n.suspicious) > 0;
                    return (
                      <g
                        key={n.id}
                        transform={`translate(${p.x}, ${p.y})`}
                        onClick={() => setSelectedId(isSelected ? null : String(n.id))}
                        style={{ cursor: "pointer", opacity: dimmed ? 0.22 : 1, transition: "opacity 120ms" }}
                      >
                        {isSelected && <circle r={p.r + 7} fill="none" stroke={color} strokeWidth={1.5} strokeDasharray="3 3" opacity={0.9} />}
                        {flagged && <circle r={p.r + 3.5} fill="none" stroke={color} strokeWidth={1} opacity={0.35} />}
                        <circle r={p.r} fill={color} fillOpacity={0.22} stroke={color} strokeWidth={isSelected ? 3 : 1.8} />
                        <circle r={Math.max(1.8, p.r * 0.22)} fill={color} />
                        <text
                          y={p.r + 12}
                          textAnchor="middle"
                          fontSize="10"
                          fill="rgb(var(--c-ink))"
                          style={{ paintOrder: "stroke", stroke: "rgb(var(--c-app))", strokeWidth: 3, strokeLinejoin: "round", pointerEvents: "none" }}
                        >
                          {String(n.id)}
                        </text>
                        <title>
                          {`${n.id} · ${n.role} · ${fmtNum(n.flows)} flows · max risk ${fmtNum(n.max_risk, 1)} · ${fmtNum(n.malicious)} malicious`}
                        </title>
                      </g>
                    );
                  })}
                </g>
              </svg>
            </div>
          )}
          {nodes.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 px-1 text-[11px] text-muted">
              {[
                { color: "#22c55e", label: "Low risk (< 25)" },
                { color: "#38bdf8", label: "Low band (≥ 25)" },
                { color: "#f59e0b", label: "Medium (≥ 50)" },
                { color: "#fb923c", label: "High (≥ 70)" },
                { color: "#f43f5e", label: "Critical (≥ 85)" },
              ].map((l) => (
                <span key={l.label} className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: l.color }} /> {l.label}
                </span>
              ))}
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-5 rounded" style={{ backgroundColor: CHART_COLORS.malicious }} /> Edge with malicious flow
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-5 rounded" style={{ backgroundColor: CHART_COLORS.suspicious }} /> Edge with suspicious flow
              </span>
              <span className="ml-auto inline-flex items-center gap-1">
                <Info size={12} /> Node size ∝ flow count · click a node to focus its neighbourhood
              </span>
            </div>
          )}
        </Panel>

        <div className="space-y-4">
          {selectedNode && selectedPos ? (
            <Panel
              title={
                <span className="flex items-center gap-2">
                  <span className="mono">{selectedNode.id}</span>
                  <SeverityBadge severity={Number(selectedNode.max_risk) >= 85 ? "critical" : Number(selectedNode.max_risk) >= 70 ? "high" : Number(selectedNode.max_risk) >= 50 ? "medium" : Number(selectedNode.max_risk) >= 25 ? "low" : "informational"} />
                </span>
              }
              subtitle={`${selectedNode.role} node · ${selectedNode.kind}${selectedNode.private ? " · private address" : ""}`}
              actions={
                <Link to={`/traffic?search=${encodeURIComponent(String(selectedNode.id))}`} className="btn btn-sm">
                  Flows <ExternalLink size={12} />
                </Link>
              }
            >
              <div className="space-y-3">
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 px-2 py-1.5">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Benign</div>
                    <div className="text-base font-semibold tabular-nums text-emerald-600 dark:text-emerald-300">{fmtNum(selectedNode.benign)}</div>
                  </div>
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 px-2 py-1.5">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Suspicious</div>
                    <div className="text-base font-semibold tabular-nums text-amber-600 dark:text-amber-300">{fmtNum(selectedNode.suspicious)}</div>
                  </div>
                  <div className="rounded-lg border border-rose-500/30 bg-rose-500/5 px-2 py-1.5">
                    <div className="text-[10px] uppercase tracking-wide text-muted">Malicious</div>
                    <div className="text-base font-semibold tabular-nums text-rose-600 dark:text-rose-300">{fmtNum(selectedNode.malicious)}</div>
                  </div>
                </div>
                <KeyValue
                  columns={2}
                  items={[
                    { label: "Total flows", value: fmtNum(selectedNode.flows) },
                    { label: "Max risk", value: fmtNum(selectedNode.max_risk, 1) },
                    { label: "Malicious ratio", value: `${(Number(selectedNode.malicious_ratio ?? 0) * 100).toFixed(1)}%` },
                    { label: "Bytes (IP length)", value: fmtBytes(selectedNode.bytes) },
                    { label: "Outbound flows", value: fmtNum(selectedNode.outbound_flows) },
                    { label: "Inbound flows", value: fmtNum(selectedNode.inbound_flows) },
                    { label: "Last seen", value: `${fmtDateTime(selectedNode.last_seen)} (${timeAgo(selectedNode.last_seen)})` },
                    { label: "Observed ports", value: asArray(selectedNode.ports).length ? asArray(selectedNode.ports).join(", ") : "—" },
                  ]}
                />
              </div>
            </Panel>
          ) : (
            <Panel title="Node inspector" subtitle="Select a node in the graph or use Find a node">
              <EmptyState icon={Crosshair} title="No node selected" className="py-6">
                Click any node to see its verdict mix, risk, observed ports and busiest connections. The graph layout places private addresses on the left and other addresses on the right; only persisted flows in the chosen window are shown.
              </EmptyState>
            </Panel>
          )}

          <Panel
            title={selectedId ? `Connections for ${selectedId}` : "Busiest connections"}
            subtitle={selectedId ? `${connectedEdges.length} edge(s) touching the selected node (top 12 shown)` : "Top 12 edges by flow count"}
            bodyClassName="p-0"
          >
            {(selectedId ? selectedConnections : edges.slice(0, 12)).length === 0 ? (
              <p className="px-4 py-6 text-center text-xs text-muted">No connections to show.</p>
            ) : (
              <ul className="divide-y divide-line/60">
                {(selectedId ? selectedConnections : edges.slice(0, 12)).map((e) => (
                  <li key={e.id} className="px-4 py-2.5">
                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      <button type="button" className="mono text-accent hover:underline" onClick={() => setSelectedId(String(e.source))}>
                        {e.source}
                      </button>
                      <ArrowRight size={11} className="text-muted" />
                      <button type="button" className="mono text-accent hover:underline" onClick={() => setSelectedId(String(e.target))}>
                        {e.target}
                      </button>
                      <span className="ml-auto text-muted">{fmtNum(e.flows)} flows</span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
                      {Number(e.malicious) > 0 && <VerdictBadge verdict="malicious" />}
                      {Number(e.suspicious) > 0 && <VerdictBadge verdict="suspicious" />}
                      {asArray<string>(e.protocols).map((p) => (
                        <Chip key={p}>{p}</Chip>
                      ))}
                      {asArray<{ port: number; flows: number }>(e.top_ports).slice(0, 3).map((p) => (
                        <Chip key={p.port} title={`${p.flows} flow(s)`}>
                          :{p.port}
                        </Chip>
                      ))}
                      <span className="ml-auto font-semibold tabular-nums" style={{ color: riskColor(Number(e.max_risk ?? 0)) }}>
                        risk {fmtNum(e.max_risk, 1)}
                      </span>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          <Panel title="How to read this view">
            <div className="space-y-2.5">
              <SectionLabel>Interpretation notes</SectionLabel>
              <ul className="list-disc space-y-1.5 pl-4 text-[11px] leading-relaxed text-muted">
                <li>Edges aggregate all persisted flows between two IP addresses in the selected window. A red edge means at least one flow between the pair was judged malicious.</li>
                <li>Node position is determined locally for readability only — it does not imply physical network location.</li>
                <li>Private (RFC 1918) and loopback addresses are grouped left; public addresses and other endpoints right.</li>
                <li>The backend caps the view at {fmtNum(stats.max_nodes)} nodes and {fmtNum(stats.max_edges)} edges; truncation flags above tell you when the cap was reached.</li>
                <li>Synthetic and live-capture traffic both use ordinary IP addresses. Use source labels on the Traffic Monitor to distinguish them.</li>
              </ul>
              {error && <ErrorBox message={error} onRetry={reload} />}
            </div>
          </Panel>
        </div>
      </div>

      <InfoNote>
        Topology is rebuilt from persisted flows each time this page loads or receives a flow event, respecting the selected time window and data source. No placeholder nodes or edges are drawn.
      </InfoNote>
    </div>
  );
}
