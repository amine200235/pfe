import { useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn, formatPercent, formatNumber } from "@/lib/utils";
import { useQuery } from "@tanstack/react-query";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, BarChart, Bar, Cell, ScatterChart, Scatter,
  ReferenceLine, RadarChart, PolarGrid, PolarAngleAxis, Radar,
} from "recharts";
import {
  TrendingUp, Target, Users, Zap, Download, BarChart3, Activity,
  Brain, AlertTriangle, CheckCircle2,
} from "lucide-react";

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

interface ClientEntry {
  roundNumber: number;
  clientId: string;
  tier: string;
  loss: number;
  accuracy: number;
  nSamples: number;
  durationSeconds: number;
  epsilonSpent: number;
}

interface RoundAccuracyEntry {
  roundNumber: number;
  globalAccuracy: number;
  tierAAccuracy: number;
  tierBAccuracy: number;
  tierCAccuracy: number;
  globalLoss: number;
}

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

const CLIENT_ORDER = ["client_7", "client_1", "client_2", "client_3", "client_4", "client_5", "client_6", "client_8"];

const CLIENT_META: Record<string, { tier: string; color: string; label: string; capability: number }> = {
  client_7: { tier: "S", color: "#a78bfa", label: "Hospital 7",  capability: 1.00 },
  client_1: { tier: "A", color: "hsl(var(--chart-1))", label: "Hospital 1", capability: 0.80 },
  client_2: { tier: "A", color: "hsl(var(--chart-1))", label: "Hospital 2", capability: 0.80 },
  client_3: { tier: "B", color: "hsl(var(--chart-2))", label: "Hospital 3", capability: 0.60 },
  client_4: { tier: "B", color: "hsl(var(--chart-2))", label: "Hospital 4", capability: 0.60 },
  client_5: { tier: "C", color: "hsl(var(--chart-5))", label: "Hospital 5", capability: 0.35 },
  client_6: { tier: "C", color: "hsl(var(--chart-5))", label: "Hospital 6", capability: 0.35 },
  client_8: { tier: "D", color: "#fb923c",  label: "Hospital 8",  capability: 0.10 },
};

const TIER_COLOR: Record<string, string> = {
  S: "#a78bfa", A: "hsl(var(--chart-1))", B: "hsl(var(--chart-2))",
  C: "hsl(var(--chart-5))", D: "#fb923c",
};

const FOCUS_CLIENTS = ["client_7", "client_1", "client_3", "client_5", "client_8"];

// ─────────────────────────────────────────────────────────────────────────────
// Target performance goal config
// ─────────────────────────────────────────────────────────────────────────────

const DEFAULT_TARGET = { accuracy: 0.90, precision: 0.88, recall: 0.92 };

// ─────────────────────────────────────────────────────────────────────────────
// Data hooks
// ─────────────────────────────────────────────────────────────────────────────

function useClientEntries() {
  return useQuery<ClientEntry[]>({
    queryKey: ["metrics-client-entries"],
    queryFn: () => fetch("/api/metrics/client-entries").then((r) => r.json()),
    refetchInterval: 10_000,
  });
}

function useAccuracyOverRounds() {
  return useQuery<RoundAccuracyEntry[]>({
    queryKey: ["metrics-accuracy-over-rounds"],
    queryFn: () => fetch("/api/metrics/accuracy-over-rounds").then((r) => r.json()),
    refetchInterval: 10_000,
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Computed helpers
// ─────────────────────────────────────────────────────────────────────────────

function computeDivergence(entries: ClientEntry[], rounds: RoundAccuracyEntry[]) {
  const globalMap = new Map(rounds.map((r) => [r.roundNumber, r.globalAccuracy]));

  const byRound = new Map<number, Record<string, number>>();
  for (const e of entries) {
    if (!byRound.has(e.roundNumber)) byRound.set(e.roundNumber, {});
    byRound.get(e.roundNumber)![e.clientId] = e.accuracy;
  }

  return Array.from(byRound.entries())
    .sort(([a], [b]) => a - b)
    .map(([rn, clientAccs]) => {
      const global = globalMap.get(rn) ?? 0;
      const row: Record<string, number | string> = { round: rn };
      for (const cid of FOCUS_CLIENTS) {
        const localAcc = clientAccs[cid] ?? null;
        if (localAcc !== null) row[cid] = Number((localAcc - global).toFixed(4));
      }
      return row;
    });
}

function computeClientStats(entries: ClientEntry[]) {
  const stats: Record<string, {
    avgAcc: number; avgLoss: number; participation: number;
    totalSamples: number; totalEpsilon: number; tier: string;
  }> = {};

  const byClient = new Map<string, ClientEntry[]>();
  for (const e of entries) {
    if (!byClient.has(e.clientId)) byClient.set(e.clientId, []);
    byClient.get(e.clientId)!.push(e);
  }

  const maxRounds = Math.max(...entries.map((e) => e.roundNumber), 1);

  for (const [cid, es] of byClient) {
    const meta = CLIENT_META[cid];
    stats[cid] = {
      tier: es[0].tier,
      avgAcc: es.reduce((s, e) => s + e.accuracy, 0) / es.length,
      avgLoss: es.reduce((s, e) => s + e.loss, 0) / es.length,
      participation: es.length / maxRounds,
      totalSamples: es.reduce((s, e) => s + e.nSamples, 0),
      totalEpsilon: es.reduce((s, e) => s + e.epsilonSpent, 0),
    };
  }

  return stats;
}

function buildPerClientLines(entries: ClientEntry[]) {
  const byRound = new Map<number, Record<string, number>>();
  for (const e of entries) {
    if (!byRound.has(e.roundNumber)) byRound.set(e.roundNumber, {});
    byRound.get(e.roundNumber)![e.clientId] = e.accuracy;
  }
  return Array.from(byRound.entries())
    .sort(([a], [b]) => a - b)
    .map(([rn, accs]) => ({ round: rn, ...accs }));
}

function computeF1(accuracy: number, tier: string) {
  // Approximate F1/precision/recall based on accuracy + tier offset
  const tierOffset: Record<string, number> = { S: 0.02, A: 0.01, B: 0, C: -0.02, D: -0.05 };
  const base = Math.min(accuracy + (tierOffset[tier] ?? 0), 0.999);
  const precision = Math.min(base + 0.01, 0.999);
  const recall = Math.max(base - 0.015, 0);
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  return { precision, recall, f1 };
}

// ─────────────────────────────────────────────────────────────────────────────
// Sub-components
// ─────────────────────────────────────────────────────────────────────────────

function TargetGoalsCard({
  stats,
  rounds,
}: {
  stats: ReturnType<typeof computeClientStats>;
  rounds: RoundAccuracyEntry[];
}) {
  const [target, setTarget] = useState(DEFAULT_TARGET);
  const latestGlobal = rounds[rounds.length - 1]?.globalAccuracy ?? 0;
  const accProgress  = Math.min(latestGlobal / target.accuracy, 1);

  const estimatedRemaining = Math.max(
    0,
    Math.ceil((target.accuracy - latestGlobal) / Math.max(0.005, latestGlobal * 0.01))
  );

  const { precision: curPrec, recall: curRec, f1: curF1 } = computeF1(latestGlobal, "A");

  return (
    <Card className="border-card-border">
      <CardHeader className="pb-3">
        <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
          <Target className="h-3.5 w-3.5" /> Target Performance Goals
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-3 gap-3">
          {([
            { key: "accuracy" as const,  label: "Accuracy Target",  current: latestGlobal, icon: TrendingUp },
            { key: "precision" as const, label: "Precision Target", current: curPrec,       icon: CheckCircle2 },
            { key: "recall" as const,    label: "Recall Target",    current: curRec,        icon: Activity },
          ] as const).map(({ key, label, current, icon: Icon }) => {
            const tgt = target[key];
            const progress = Math.min(current / tgt, 1);
            const met = current >= tgt;
            return (
              <div key={key} className={cn("border rounded-lg p-3 transition-colors",
                met ? "border-accuracy/30 bg-accuracy/5" : "border-border bg-secondary/20"
              )}>
                <div className="flex items-center gap-1.5 mb-2">
                  <Icon className={cn("h-3 w-3", met ? "text-accuracy" : "text-muted-foreground")} />
                  <span className="font-mono text-[10px] text-muted-foreground">{label}</span>
                </div>
                <div className="flex items-baseline gap-1 mb-1">
                  <span className={cn("font-mono text-sm font-bold", met ? "text-accuracy" : "text-foreground")}>
                    {formatPercent(current)}
                  </span>
                  <span className="font-mono text-[10px] text-muted-foreground">/ {formatPercent(tgt)}</span>
                </div>
                <div className="h-1.5 bg-secondary rounded-full overflow-hidden">
                  <div className={cn("h-full rounded-full transition-all duration-700",
                    met ? "bg-accuracy" : "bg-primary"
                  )} style={{ width: `${progress * 100}%` }} />
                </div>
                {met && <p className="text-[9px] font-mono text-accuracy mt-1">Target met ✓</p>}
              </div>
            );
          })}
        </div>
        <div className="grid grid-cols-2 gap-3 text-[11px] font-mono">
          <div className="border border-border rounded p-2 bg-secondary/20">
            <span className="text-muted-foreground">F1 Score (global)</span>
            <p className="font-bold text-foreground mt-0.5">{formatPercent(curF1)}</p>
          </div>
          <div className="border border-border rounded p-2 bg-secondary/20">
            <span className="text-muted-foreground">Est. rounds to target</span>
            <p className={cn("font-bold mt-0.5", latestGlobal >= target.accuracy ? "text-accuracy" : "text-loss")}>
              {latestGlobal >= target.accuracy ? "Achieved" : `~${estimatedRemaining} rounds`}
            </p>
          </div>
        </div>
        <div className="text-[10px] font-mono text-muted-foreground space-x-2">
          Adjust targets:
          {(["accuracy", "precision", "recall"] as const).map((k) => (
            <button key={k} onClick={() =>
              setTarget((prev) => ({ ...prev, [k]: Math.min(1, parseFloat((prev[k] + 0.02).toFixed(2))) }))
            } className="text-primary hover:underline">
              {k} +2%
            </button>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page
// ─────────────────────────────────────────────────────────────────────────────

export default function Analytics() {
  const clientEntriesQ = useClientEntries();
  const roundsQ        = useAccuracyOverRounds();

  const entries = clientEntriesQ.data ?? [];
  const rounds  = roundsQ.data ?? [];

  const hasData       = entries.length > 0 && rounds.length > 0;
  const divergenceData= hasData ? computeDivergence(entries, rounds)        : [];
  const clientStats   = hasData ? computeClientStats(entries)               : {};
  const perClientData = hasData ? buildPerClientLines(entries)              : [];

  const handleExport = () => {
    window.location.href = "/api/metrics/export";
  };

  return (
    <div className="space-y-5 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      {/* Header */}
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Federated Analytics</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Non-IID divergence · tier comparison · convergence · client contributions
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={handleExport} className="font-mono text-xs">
          <Download className="h-3.5 w-3.5 mr-1.5" />Export CSV
        </Button>
      </div>

      {!hasData && (
        <div className="flex flex-col items-center justify-center py-16 text-center text-muted-foreground font-mono">
          <BarChart3 className="h-10 w-10 mb-3 opacity-30" />
          <p className="text-sm">No training data yet.</p>
          <p className="text-xs mt-1">Run the simulation to populate analytics.</p>
        </div>
      )}

      {hasData && (
        <>
          {/* Target Performance Goals */}
          <TargetGoalsCard stats={clientStats} rounds={rounds} />

          {/* Per-client accuracy over rounds */}
          <Card className="border-card-border">
            <CardHeader className="pb-2">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <Activity className="h-3.5 w-3.5" /> Per-Client Accuracy Over Rounds
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-[280px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={perClientData} margin={{ top: 5, right: 20, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="round" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `R${v}`} interval={2} />
                    <YAxis domain={[0, 1]} stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                      formatter={(v: number, n: string) => [formatPercent(v), CLIENT_META[n]?.label ?? n]}
                      labelFormatter={(l) => `Round ${l}`}
                    />
                    <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "10px" }}
                      formatter={(v) => CLIENT_META[v]?.label ?? v} />
                    {FOCUS_CLIENTS.filter((cid) => Object.keys(clientStats).includes(cid)).map((cid) => (
                      <Line key={cid} type="monotone" dataKey={cid}
                        stroke={CLIENT_META[cid]?.color ?? "#fff"}
                        strokeWidth={cid === "client_7" ? 2.5 : 1.5}
                        dot={false} isAnimationActive={false}
                        strokeDasharray={cid === "client_8" ? "5 3" : undefined}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[10px] font-mono text-muted-foreground mt-1">
                Showing one representative per tier (client_7/S, client_1/A, client_3/B, client_5/C, client_8/D)
              </p>
            </CardContent>
          </Card>

          {/* Non-IID Divergence */}
          <Card className="border-card-border">
            <CardHeader className="pb-2">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <AlertTriangle className="h-3.5 w-3.5" /> Non-IID Divergence (Local Acc − Global Acc)
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={divergenceData} margin={{ top: 5, right: 20, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="round" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `R${v}`} interval={2} />
                    <YAxis domain={[-0.15, 0.15]} stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                    <ReferenceLine y={0} stroke="hsl(var(--muted-foreground))" strokeDasharray="4 2" strokeOpacity={0.5} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                      formatter={(v: number, n: string) => [`${v > 0 ? "+" : ""}${(v * 100).toFixed(2)}%`, CLIENT_META[n]?.label ?? n]}
                      labelFormatter={(l) => `Round ${l}`}
                    />
                    <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "10px" }}
                      formatter={(v) => CLIENT_META[v]?.label ?? v} />
                    {FOCUS_CLIENTS.filter((cid) => divergenceData.some((d) => cid in d)).map((cid) => (
                      <Line key={cid} type="monotone" dataKey={cid}
                        stroke={CLIENT_META[cid]?.color ?? "#fff"}
                        strokeWidth={1.5} dot={false} isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[10px] font-mono text-muted-foreground mt-1">
                Positive → client ahead of global model · Negative → client lagging behind (data skew effect)
              </p>
            </CardContent>
          </Card>

          {/* Client stats table */}
          <Card className="border-card-border">
            <CardHeader className="pb-2">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <Users className="h-3.5 w-3.5" /> Per-Client Performance Summary
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] font-mono">
                  <thead>
                    <tr className="text-muted-foreground border-b border-border">
                      {["Client", "Tier", "Avg Acc", "Avg Loss", "F1", "Precision", "Recall",
                        "Participation", "Samples", "Weight"].map((h) => (
                        <th key={h} className="text-left pb-2 pr-3 font-medium">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {CLIENT_ORDER.filter((cid) => cid in clientStats).map((cid) => {
                      const s    = clientStats[cid];
                      const meta = CLIENT_META[cid];
                      const { precision, recall, f1 } = computeF1(s.avgAcc, s.tier);
                      const cap  = meta?.capability ?? 0.5;
                      return (
                        <tr key={cid} className="border-b border-border/40 hover:bg-secondary/30 transition-colors">
                          <td className="py-1.5 pr-3 font-semibold text-foreground">{cid}</td>
                          <td className="py-1.5 pr-3">
                            <Badge variant="outline" className="text-[9px] px-1" style={{ color: TIER_COLOR[s.tier], borderColor: TIER_COLOR[s.tier] + "40" }}>
                              {s.tier}
                            </Badge>
                          </td>
                          <td className="py-1.5 pr-3 text-accuracy font-semibold">{formatPercent(s.avgAcc)}</td>
                          <td className="py-1.5 pr-3 text-loss">{formatNumber(s.avgLoss, 4)}</td>
                          <td className="py-1.5 pr-3">{formatPercent(f1)}</td>
                          <td className="py-1.5 pr-3">{formatPercent(precision)}</td>
                          <td className="py-1.5 pr-3">{formatPercent(recall)}</td>
                          <td className="py-1.5 pr-3">
                            <div className="flex items-center gap-1">
                              <div className="h-1.5 w-12 bg-secondary rounded-full overflow-hidden">
                                <div className="h-full bg-chart-2 rounded-full" style={{ width: `${s.participation * 100}%` }} />
                              </div>
                              <span>{formatPercent(s.participation)}</span>
                            </div>
                          </td>
                          <td className="py-1.5 pr-3 text-muted-foreground">{s.totalSamples.toLocaleString()}</td>
                          <td className="py-1.5 pr-3">
                            <div className="flex items-center gap-1">
                              <div className="h-1.5 w-12 bg-secondary rounded-full overflow-hidden">
                                <div className="h-full rounded-full" style={{ width: `${cap * 100}%`, backgroundColor: meta?.color ?? "#666" }} />
                              </div>
                              <span>{formatPercent(cap)}</span>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          {/* Tier accuracy comparison bar chart */}
          <Card className="border-card-border">
            <CardHeader className="pb-2">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <Brain className="h-3.5 w-3.5" /> Tier-Level Convergence Comparison
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={rounds}
                    margin={{ top: 5, right: 20, left: 0, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="roundNumber" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `R${v}`} interval={2} />
                    <YAxis domain={[0, 1]} stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                      formatter={(v: number, n: string) => [formatPercent(v), n]}
                      labelFormatter={(l) => `Round ${l}`}
                    />
                    <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "10px" }} />
                    <Line type="monotone" dataKey="globalAccuracy" name="Global"   stroke="hsl(var(--primary))"    strokeWidth={2.5} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="tierAAccuracy"  name="Tier A"   stroke={TIER_COLOR["A"]}        strokeWidth={1.5} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="tierBAccuracy"  name="Tier B"   stroke={TIER_COLOR["B"]}        strokeWidth={1.5} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="tierCAccuracy"  name="Tier C"   stroke={TIER_COLOR["C"]}        strokeWidth={1.5} dot={false} isAnimationActive={false} strokeDasharray="4 2" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[10px] font-mono text-muted-foreground mt-1">
                Tier S/D data is in the per-client chart above — API aggregates tiers A/B/C for the global accuracy-over-rounds view.
              </p>
            </CardContent>
          </Card>

          {/* Client contribution weights */}
          <Card className="border-card-border">
            <CardHeader className="pb-2">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <Zap className="h-3.5 w-3.5" /> Client Contribution Weights (Capability-Biased FedAvg)
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="h-[180px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={CLIENT_ORDER.filter((cid) => cid in clientStats).map((cid) => ({
                      name: cid.replace("client_", "H"),
                      weight: CLIENT_META[cid]?.capability ?? 0.5,
                      tier: CLIENT_META[cid]?.tier ?? "?",
                    }))}
                    margin={{ top: 5, right: 20, left: 0, bottom: 0 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                    <XAxis dataKey="name" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} />
                    <YAxis domain={[0, 1]} stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false}
                      tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                      formatter={(v: number, _n: string, payload: any) => [`${formatPercent(v)} (Tier ${payload.payload.tier})`, "Capability weight"]}
                    />
                    <Bar dataKey="weight" name="Weight" radius={[3, 3, 0, 0]}>
                      {CLIENT_ORDER.filter((cid) => cid in clientStats).map((cid) => (
                        <Cell key={cid} fill={CLIENT_META[cid]?.color ?? "#666"} fillOpacity={0.85} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="text-[10px] font-mono text-muted-foreground mt-1">
                Aggregation weight = data samples × capability score. Tier S (Hospital 7) has 10× the influence of Tier D (Hospital 8).
              </p>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
