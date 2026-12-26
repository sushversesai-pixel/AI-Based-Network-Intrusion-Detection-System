import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CHART_COLORS, fmtNum, fmtTime } from "../lib/format";

const TOOLTIP_STYLE = {
  backgroundColor: "rgb(var(--c-panel))",
  border: "1px solid rgb(var(--c-line))",
  borderRadius: 10,
  color: "rgb(var(--c-ink))",
  fontSize: 12,
  boxShadow: "0 8px 24px rgb(0 0 0 / 0.25)",
};

const AXIS_TICK = { fill: "rgb(var(--c-muted))", fontSize: 11 };
const GRID_STROKE = "rgb(var(--c-line))";

export interface TimePoint {
  t: string;
  benign: number;
  suspicious: number;
  malicious: number;
  total: number;
}

export function VerdictDonut({
  benign,
  suspicious,
  malicious,
  height = 210,
}: {
  benign: number;
  suspicious: number;
  malicious: number;
  height?: number;
}) {
  const total = benign + suspicious + malicious;
  const data = [
    { name: "Benign", key: "benign", value: benign, color: CHART_COLORS.benign },
    { name: "Suspicious", key: "suspicious", value: suspicious, color: CHART_COLORS.suspicious },
    { name: "Malicious", key: "malicious", value: malicious, color: CHART_COLORS.malicious },
  ];
  if (total === 0) {
    return (
      <div style={{ height }} className="flex items-center justify-center text-xs text-muted">
        No flows in this window
      </div>
    );
  }
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie dataKey="value" nameKey="name" data={data} innerRadius="58%" outerRadius="82%" paddingAngle={2} stroke="rgb(var(--c-panel))" strokeWidth={2} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.key} fill={d.color} />
            ))}
          </Pie>
          <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(value: any, name: any) => [`${fmtNum(Number(value))} flows`, String(name)]} />
          <Legend wrapperStyle={{ fontSize: 12 }} iconType="circle" iconSize={8} />
        </PieChart>
      </ResponsiveContainer>
    </div>
  );
}

export function VerdictTimeSeries({ points, height = 240 }: { points: TimePoint[]; height?: number }) {
  const data = points.map((p) => ({ ...p, label: fmtTime(p.t) }));
  const empty = points.every((p) => p.total === 0);
  return (
    <div style={{ height }} className="relative">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
          <defs>
            <linearGradient id="gBenign" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={CHART_COLORS.benign} stopOpacity={0.55} />
              <stop offset="100%" stopColor={CHART_COLORS.benign} stopOpacity={0.05} />
            </linearGradient>
            <linearGradient id="gSuspicious" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={CHART_COLORS.suspicious} stopOpacity={0.6} />
              <stop offset="100%" stopColor={CHART_COLORS.suspicious} stopOpacity={0.05} />
            </linearGradient>
            <linearGradient id="gMalicious" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={CHART_COLORS.malicious} stopOpacity={0.65} />
              <stop offset="100%" stopColor={CHART_COLORS.malicious} stopOpacity={0.05} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} vertical={false} />
          <XAxis dataKey="label" tick={AXIS_TICK} minTickGap={28} tickLine={false} axisLine={{ stroke: GRID_STROKE }} />
          <YAxis tick={AXIS_TICK} allowDecimals={false} tickLine={false} axisLine={false} width={46} />
          <Tooltip contentStyle={TOOLTIP_STYLE} labelStyle={{ color: "rgb(var(--c-muted))" }} />
          <Legend wrapperStyle={{ fontSize: 12 }} iconType="circle" iconSize={8} />
          <Area type="monotone" dataKey="benign" name="Benign" stackId="1" stroke={CHART_COLORS.benign} fill="url(#gBenign)" strokeWidth={1.5} isAnimationActive={false} />
          <Area type="monotone" dataKey="suspicious" name="Suspicious" stackId="1" stroke={CHART_COLORS.suspicious} fill="url(#gSuspicious)" strokeWidth={1.5} isAnimationActive={false} />
          <Area type="monotone" dataKey="malicious" name="Malicious" stackId="1" stroke={CHART_COLORS.malicious} fill="url(#gMalicious)" strokeWidth={1.5} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
      {empty && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-muted">
          No flows persisted in this window
        </div>
      )}
    </div>
  );
}

export interface RankItem {
  name: string;
  value: number;
  color?: string;
  sub?: string;
}

export function RankBars({
  data,
  height,
  unit = "",
  color = CHART_COLORS.accent,
  maxItems = 8,
  labelWidth = 140,
}: {
  data: RankItem[];
  height?: number;
  unit?: string;
  color?: string;
  maxItems?: number;
  labelWidth?: number;
}) {
  const rows = data.slice(0, maxItems).map((d) => ({ ...d, color: d.color ?? color }));
  if (rows.length === 0) {
    return <div className="flex h-32 items-center justify-center text-xs text-muted">No data</div>;
  }
  const h = height ?? Math.max(120, rows.length * 30 + 24);
  return (
    <div style={{ height: h }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 18, left: 4, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} horizontal={false} />
          <XAxis type="number" tick={AXIS_TICK} allowDecimals={false} tickLine={false} axisLine={false} />
          <YAxis type="category" dataKey="name" width={labelWidth} tick={{ ...AXIS_TICK, fontSize: 11 }} tickLine={false} axisLine={false} />
          <Tooltip
            contentStyle={TOOLTIP_STYLE}
            cursor={{ fill: "rgb(var(--c-raised) / 0.6)" }}
            formatter={(value: any, _name: any, item: any) => [`${fmtNum(Number(value))}${unit ? ` ${unit}` : ""}`, item?.payload?.sub ?? "Count"]}
          />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} isAnimationActive={false} barSize={16}>
            {rows.map((d, i) => (
              <Cell key={`${d.name}-${i}`} fill={d.color} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function CurveChart({
  series,
  xLabel,
  yLabel,
  height = 240,
  xDomain,
  yDomain,
  refLine,
}: {
  series: Array<{ name: string; color: string; data: Array<{ x: number; y: number }> }>;
  xLabel?: string;
  yLabel?: string;
  height?: number;
  xDomain?: [number, number];
  yDomain?: [number, number];
  refLine?: { x?: number; y?: number };
}) {
  // Merge all series on a shared x axis (curves are aligned by index in this app).
  const len = Math.max(0, ...series.map((s) => s.data.length));
  const merged: Array<Record<string, number | null>> = [];
  for (let i = 0; i < len; i += 1) {
    const row: Record<string, number | null> = { x: series[0]?.data[i]?.x ?? i };
    series.forEach((s, si) => {
      row[`y${si}`] = s.data[i]?.y ?? null;
      if (si > 0 && series[si].data[i]?.x !== undefined) row.x = series[si].data[i].x;
    });
    merged.push(row);
  }
  if (merged.length === 0) {
    return <div className="flex h-32 items-center justify-center text-xs text-muted">No curve data</div>;
  }
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={merged} margin={{ top: 8, right: 16, left: -10, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
          <XAxis type="number" dataKey="x" domain={xDomain ?? [0, 1]} tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: GRID_STROKE }} tickFormatter={(v: any) => Number(v).toFixed(1)} label={xLabel ? { value: xLabel, position: "insideBottom", offset: -2, fill: "rgb(var(--c-muted))", fontSize: 11 } : undefined} />
          <YAxis domain={yDomain ?? [0, 1]} tick={AXIS_TICK} tickLine={false} axisLine={false} tickFormatter={(v: any) => Number(v).toFixed(1)} width={46} label={yLabel ? { value: yLabel, angle: -90, position: "insideLeft", fill: "rgb(var(--c-muted))", fontSize: 11 } : undefined} />
          <Tooltip contentStyle={TOOLTIP_STYLE} labelStyle={{ color: "rgb(var(--c-muted))" }} formatter={(value: any) => Number(value).toFixed(3)} labelFormatter={(v: any) => `x = ${Number(v).toFixed(3)}`} />
          {series.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" iconSize={14} />}
          {refLine?.x !== undefined && <ReferenceLine x={refLine.x} stroke="rgb(var(--c-muted))" strokeDasharray="4 4" />}
          {refLine?.y !== undefined && <ReferenceLine y={refLine.y} stroke="rgb(var(--c-muted))" strokeDasharray="4 4" />}
          {series.map((s, si) => (
            <Line key={s.name} type="monotone" dataKey={`y${si}`} name={s.name} stroke={s.color} strokeWidth={2} dot={false} isAnimationActive={false} connectNulls />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function HistoryChart({
  history,
  height = 220,
}: {
  history: Array<{ step: string; val_macro_f1?: number | null; val_accuracy?: number | null }>;
  height?: number;
}) {
  if (!history.length) {
    return <div className="flex h-32 items-center justify-center text-xs text-muted">No training history recorded</div>;
  }
  return (
    <div style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={history} margin={{ top: 8, right: 16, left: -14, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
          <XAxis dataKey="step" tick={AXIS_TICK} tickLine={false} axisLine={{ stroke: GRID_STROKE }} />
          <YAxis domain={[0, 1]} tick={AXIS_TICK} tickLine={false} axisLine={false} width={46} tickFormatter={(v: any) => Number(v).toFixed(1)} />
          <Tooltip contentStyle={TOOLTIP_STYLE} labelStyle={{ color: "rgb(var(--c-muted))" }} formatter={(value: any) => Number(value).toFixed(4)} />
          <Legend wrapperStyle={{ fontSize: 12 }} iconType="plainline" iconSize={14} />
          <Line type="monotone" dataKey="val_macro_f1" name="Validation macro F1" stroke={CHART_COLORS.accent} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} connectNulls />
          <Line type="monotone" dataKey="val_accuracy" name="Validation accuracy" stroke={CHART_COLORS.accent2} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
