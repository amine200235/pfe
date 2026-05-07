import { useGetMetricsSummary, useGetAccuracyOverRounds } from "@workspace/api-client-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatNumber, formatPercent } from "@/lib/utils";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import {
  ResponsiveContainer, AreaChart, Area, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from "recharts";
import {
  Activity, ShieldAlert, Users, Zap, TrendingUp, TrendingDown,
  Brain, Layers, Lock, GitBranch, Cpu, Shuffle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";

const ALGO_PARAMS = [
  { label: "Backbone",     value: "EfficientNet-B0", icon: Brain },
  { label: "FL Strategy",  value: "FedProx (μ=0.01)", icon: GitBranch },
  { label: "Aggregation",  value: "Weighted FedAvg", icon: Layers },
  { label: "Distribution", value: "Non-IID Dir(α=0.3)", icon: Shuffle },
  { label: "Rounds",       value: "30 total", icon: Zap },
  { label: "Privacy",      value: "DP-SGD (ε≈1.0, δ=1e-5)", icon: Lock },
  { label: "Image Res.",   value: "160 × 160 px", icon: Cpu },
  { label: "Task",         value: "Binary (Normal / Pneumonia)", icon: Activity },
];

export default function Dashboard() {
  const { data: summary, isLoading: sl, isError: se, refetch: rs } = useGetMetricsSummary();
  const { data: accuracyData, isLoading: al, isError: ae, refetch: ra } = useGetAccuracyOverRounds();

  if (sl || al) return <LoadingState text="Loading aggregated telemetry..." />;
  if (se || ae || !summary || !accuracyData) return <ErrorState onRetry={() => { rs(); ra(); }} />;

  const delta = summary.latestAccuracy - summary.bestAccuracy;

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Global Telemetry</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Federated learning progress — EfficientNet-B0 · FedProx · 6 hospitals
          </p>
        </div>
        <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20 font-mono text-xs hidden md:flex">
          <span className="relative flex h-2 w-2 mr-2">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-accuracy opacity-75" />
            <span className="relative inline-flex rounded-full h-2 w-2 bg-accuracy" />
          </span>
          TRAINING COMPLETE
        </Badge>
      </div>

      {/* KPI row */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-global-accuracy">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Global Accuracy</CardTitle>
            <Activity className="h-4 w-4 text-accuracy" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{formatPercent(summary.latestAccuracy)}</div>
            <p className="text-xs text-muted-foreground mt-1 flex items-center gap-1 font-mono">
              {delta >= 0
                ? <span className="text-accuracy flex items-center"><TrendingUp className="h-3 w-3 mr-1" /> at peak</span>
                : <span className="text-loss flex items-center"><TrendingDown className="h-3 w-3 mr-1" />{formatPercent(Math.abs(delta))} below peak</span>
              }
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-privacy">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Privacy Budget</CardTitle>
            <ShieldAlert className="h-4 w-4 text-privacy" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">ε {formatNumber(summary.totalEpsilonSpent)}</div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">Cumulative DP-SGD cost</p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-nodes">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Active Nodes</CardTitle>
            <Users className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">
              {summary.totalClientsConnected} <span className="text-sm text-muted-foreground font-sans font-normal">/ 6</span>
            </div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">1 dropout at R28 (FedProx)</p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-rounds">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Training Rounds</CardTitle>
            <Zap className="h-4 w-4 text-chart-5" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{summary.completedRounds}</div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              Avg {formatNumber(summary.averageDurationSeconds)}s / round
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Tier accuracy breakdown */}
      <div className="grid gap-4 md:grid-cols-3">
        {[
          { tier: "A", label: "Tier A — GPU Servers", acc: summary.tierAAccuracy, color: "text-chart-1", bg: "bg-chart-1/10 border-chart-1/20", desc: "1 CPU · 1G RAM · batch 16" },
          { tier: "B", label: "Tier B — Workstations", acc: summary.tierBAccuracy, color: "text-chart-2", bg: "bg-chart-2/10 border-chart-2/20", desc: "0.75 CPU · 768M RAM · batch 8" },
          { tier: "C", label: "Tier C — Edge (INT8)", acc: summary.tierCAccuracy, color: "text-chart-5", bg: "bg-chart-5/10 border-chart-5/20", desc: "0.5 CPU · 384M RAM · batch 4" },
        ].map(({ tier, label, acc, color, bg, desc }) => (
          <Card key={tier} className={`border ${bg}`} data-testid={`tier-card-${tier}`}>
            <CardHeader className="pb-2">
              <div className="flex items-center justify-between">
                <CardTitle className={`font-mono text-xs uppercase tracking-wider ${color}`}>{label}</CardTitle>
                <Badge variant="outline" className={`${bg} ${color} font-mono text-[10px]`}>Tier {tier}</Badge>
              </div>
            </CardHeader>
            <CardContent>
              <div className={`text-3xl font-bold font-mono ${color}`}>{formatPercent(acc)}</div>
              <p className="text-xs text-muted-foreground font-mono mt-1">{desc}</p>
              <div className="mt-3 h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                <div className={`h-full rounded-full transition-all duration-1000 ${
                  tier === "A" ? "bg-chart-1" : tier === "B" ? "bg-chart-2" : "bg-chart-5"
                }`} style={{ width: `${acc * 100}%` }} />
              </div>
            </CardContent>
          </Card>
        ))}
      </div>

      {/* Global convergence chart */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider">
            Model Convergence — Global Accuracy & Loss
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-[320px] w-full mt-2">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={accuracyData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="colorAcc" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="hsl(var(--accuracy))" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="hsl(var(--accuracy))" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="colorLoss" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="hsl(var(--loss))" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="hsl(var(--loss))" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                <XAxis dataKey="roundNumber" stroke="hsl(var(--muted-foreground))" fontSize={12} tickLine={false} axisLine={false} tickFormatter={(v) => `R${v}`} />
                <YAxis yAxisId="left" stroke="hsl(var(--muted-foreground))" fontSize={12} tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} domain={[0, 1]} />
                <YAxis yAxisId="right" orientation="right" stroke="hsl(var(--muted-foreground))" fontSize={12} tickLine={false} axisLine={false} domain={[0, "auto"]} />
                <Tooltip
                  contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "8px", color: "hsl(var(--foreground))", fontFamily: "var(--app-font-mono)" }}
                  itemStyle={{ fontFamily: "var(--app-font-mono)" }}
                  labelStyle={{ color: "hsl(var(--muted-foreground))", marginBottom: "8px", fontFamily: "var(--app-font-mono)" }}
                  formatter={(val: number, name: string) => name === "Accuracy" ? [formatPercent(val), name] : [formatNumber(val, 4), name]}
                  labelFormatter={(l) => `Round ${l}`}
                />
                <Legend iconType="circle" wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "12px" }} />
                <Area yAxisId="left" type="monotone" dataKey="globalAccuracy" name="Accuracy" stroke="hsl(var(--accuracy))" fillOpacity={1} fill="url(#colorAcc)" strokeWidth={2} activeDot={{ r: 6, fill: "hsl(var(--accuracy))", stroke: "hsl(var(--background))", strokeWidth: 2 }} />
                <Area yAxisId="right" type="monotone" dataKey="globalLoss" name="Loss" stroke="hsl(var(--loss))" fillOpacity={1} fill="url(#colorLoss)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Per-tier accuracy lines */}
      <Card className="border-card-border">
        <CardHeader>
          <div className="flex items-start justify-between">
            <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider">
              Non-IID Tier Divergence
            </CardTitle>
            <span className="text-xs font-mono text-muted-foreground hidden sm:block">
              Dirichlet(α=0.3) — skewed class distribution per hospital
            </span>
          </div>
        </CardHeader>
        <CardContent>
          <div className="h-[280px] w-full mt-2">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={accuracyData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                <XAxis dataKey="roundNumber" stroke="hsl(var(--muted-foreground))" fontSize={12} tickLine={false} axisLine={false} tickFormatter={(v) => `R${v}`} />
                <YAxis stroke="hsl(var(--muted-foreground))" fontSize={12} tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "8px", color: "hsl(var(--foreground))", fontFamily: "var(--app-font-mono)" }}
                  itemStyle={{ fontFamily: "var(--app-font-mono)" }}
                  labelStyle={{ color: "hsl(var(--muted-foreground))", marginBottom: "8px", fontFamily: "var(--app-font-mono)" }}
                  formatter={(val: number, name: string) => [formatPercent(val), name]}
                  labelFormatter={(l) => `Round ${l}`}
                />
                <Legend iconType="circle" wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "12px" }} />
                <Line type="monotone" dataKey="tierAAccuracy" name="Tier A (GPU)" stroke="hsl(var(--chart-1))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} />
                <Line type="monotone" dataKey="tierBAccuracy" name="Tier B (CPU)" stroke="hsl(var(--chart-2))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} />
                <Line type="monotone" dataKey="tierCAccuracy" name="Tier C (Edge)" stroke="hsl(var(--chart-5))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} strokeDasharray="5 3" />
                <Line type="monotone" dataKey="globalAccuracy" name="Global" stroke="hsl(var(--foreground))" strokeWidth={1.5} dot={false} activeDot={{ r: 5 }} opacity={0.4} strokeDasharray="2 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Algorithm config panel */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Brain className="h-4 w-4" /> Model & Algorithm Configuration
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {ALGO_PARAMS.map(({ label, value, icon: Icon }) => (
              <div key={label} className="bg-secondary/40 border border-border rounded p-3 hover:border-primary/30 transition-colors" data-testid={`algo-param-${label.toLowerCase().replace(/\s+/g, "-")}`}>
                <div className="flex items-center gap-1.5 mb-2">
                  <Icon className="h-3 w-3 text-muted-foreground" />
                  <span className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">{label}</span>
                </div>
                <p className="text-xs font-mono text-foreground font-medium leading-snug">{value}</p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
