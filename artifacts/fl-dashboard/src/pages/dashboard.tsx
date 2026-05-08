import { useGetMetricsSummary, useGetAccuracyOverRounds } from "@workspace/api-client-react";
import { useFlConfig, getTierUi } from "@/hooks/use-fl-config";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatNumber, formatPercent, formatBytes } from "@/lib/utils";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import {
  ResponsiveContainer, AreaChart, Area, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend,
} from "recharts";
import {
  Activity, ShieldAlert, Users, Zap, TrendingUp, TrendingDown,
  Brain, Layers, Lock, GitBranch, Cpu, Shuffle, Database,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { useQuery } from "@tanstack/react-query";

interface FlStatus {
  status: string;
  current_round: number;
  total_rounds: number;
  model_params: number;
  architecture: string;
  fl_strategy: string;
  privacy: string;
  quantisation: string;
  dataset: string;
  servers: number;
  total_clients: number;
  tiers: string;
}

function useFlStatus() {
  return useQuery<FlStatus>({
    queryKey: ["fl-status"],
    queryFn: () => fetch("/fl/status").then((r) => r.json()),
    refetchInterval: 8_000,
    retry: 1,
  });
}

export default function Dashboard() {
  const { data: summary, isLoading: sl, isError: se, refetch: rs } = useGetMetricsSummary();
  const { data: accuracyData, isLoading: al, isError: ae, refetch: ra } = useGetAccuracyOverRounds();
  const { data: flStatus } = useFlStatus();
  const { data: flConfig } = useFlConfig();

  if (sl || al) return <LoadingState text="Loading aggregated telemetry..." />;
  if (se || ae || !summary || !accuracyData) return <ErrorState onRetry={() => { rs(); ra(); }} />;

  const delta = summary.latestAccuracy - summary.bestAccuracy;
  const totalClients = flConfig?.clients?.length ?? summary.totalClientsConnected;
  const totalRounds = flConfig?.total_rounds ?? 30;
  const simComplete = flStatus?.status === "complete";

  // Build ALGO_PARAMS dynamically from live Python metadata
  const algoParams = flStatus ? [
    { label: "Backbone",     value: flStatus.architecture?.split(" ")[0] ?? "MedicalCNN", icon: Brain },
    { label: "FL Strategy",  value: flStatus.fl_strategy ?? "FedProx",                    icon: GitBranch },
    { label: "Aggregation",  value: "Weighted FedAvg",                                     icon: Layers },
    {
      label: "Distribution",
      value: `Non-IID Dir(α=${flConfig?.hyperparams?.dirichlet_alpha ?? 0.3})`,
      icon: Shuffle,
    },
    { label: "Rounds",       value: `${totalRounds} total`,                                icon: Zap },
    {
      label: "Privacy",
      value: `DP-SGD (σ=${flConfig?.hyperparams?.sigma ?? "?"}, δ=${flConfig?.hyperparams?.delta ?? "?"})`,
      icon: Lock,
    },
    { label: "Dataset",      value: flStatus.dataset ?? "Synthetic 32×32",                icon: Cpu },
    { label: "Task",         value: "Binary (Normal / Pneumonia)",                        icon: Activity },
  ] : [];

  // Derive unique tiers that actually have data
  const tiersWithData = ["S", "A", "B", "C", "D"].filter((tier) => {
    const key = `tier${tier}Accuracy` as keyof typeof summary;
    return (summary[key] as number) > 0;
  });

  const tierAccKey = (t: string) => `tier${t}Accuracy` as keyof typeof summary;

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Global Telemetry</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Federated learning progress — {flStatus?.architecture?.split(" ")[0] ?? "CNN"} · {flStatus?.fl_strategy?.split(" ")[0] ?? "FedProx"} · {totalClients} hospitals
          </p>
        </div>
        {simComplete && (
          <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20 font-mono text-xs hidden md:flex">
            <span className="relative flex h-2 w-2 mr-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-accuracy opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-accuracy" />
            </span>
            TRAINING COMPLETE
          </Badge>
        )}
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
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              δ = {flConfig?.hyperparams?.delta?.toExponential(0) ?? "1e-5"} · Cumulative DP-SGD
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-nodes">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Active Nodes</CardTitle>
            <Users className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">
              {summary.totalClientsConnected}{" "}
              <span className="text-sm text-muted-foreground font-sans font-normal">/ {totalClients}</span>
            </div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              {flStatus?.tiers ?? "S/A/B/C/D"} · {flStatus?.servers ?? 2} FL servers
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors" data-testid="kpi-rounds">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Training Rounds</CardTitle>
            <Zap className="h-4 w-4 text-chart-5" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">
              {summary.completedRounds}
              <span className="text-sm text-muted-foreground font-sans font-normal"> / {totalRounds}</span>
            </div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              Avg {formatNumber(summary.averageDurationSeconds)}s · {summary.totalBytesTransferred ? formatBytes(summary.totalBytesTransferred) : "—"} total
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Tier accuracy breakdown — only tiers with actual data */}
      {tiersWithData.length > 0 && (
        <div className={`grid gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-${Math.min(tiersWithData.length, 5)}`}>
          {tiersWithData.map((tier) => {
            const ui = getTierUi(tier);
            const acc = (summary[tierAccKey(tier)] as number) ?? 0;
            const cfg = flConfig?.clients.filter((c) => c.tier === tier) ?? [];
            const specParts: string[] = [];
            if (cfg[0]) {
              specParts.push(`${cfg[0].cpu_limit} CPU`);
              specParts.push(`${cfg[0].ram_limit_mb >= 1024 ? `${cfg[0].ram_limit_mb / 1024}G` : `${cfg[0].ram_limit_mb}M`} RAM`);
              specParts.push(`batch ${cfg[0].batch_size}`);
            }
            return (
              <Card key={tier} className={`border ${ui.bgClass}`} data-testid={`tier-card-${tier}`}>
                <CardHeader className="pb-2">
                  <div className="flex items-center justify-between">
                    <CardTitle className={`font-mono text-xs uppercase tracking-wider ${ui.color}`}>
                      Tier {tier} — {ui.label}
                    </CardTitle>
                    <Badge variant="outline" className={`${ui.badge} font-mono text-[10px]`}>
                      {cfg.length} node{cfg.length !== 1 ? "s" : ""}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent>
                  <div className={`text-3xl font-bold font-mono ${ui.color}`}>{formatPercent(acc)}</div>
                  {specParts.length > 0 && (
                    <p className="text-xs text-muted-foreground font-mono mt-1">{specParts.join(" · ")}</p>
                  )}
                  <div className="mt-3 h-1.5 w-full bg-secondary rounded-full overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all duration-1000"
                      style={{ width: `${acc * 100}%`, backgroundColor: `hsl(var(--${tier === "A" ? "chart-1" : tier === "B" ? "chart-2" : tier === "C" ? "chart-5" : "primary"}))` }}
                    />
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}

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
              Dirichlet(α={flConfig?.hyperparams?.dirichlet_alpha ?? 0.3}) — skewed class distribution per hospital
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
                  formatter={(val: number, name: string) => [formatPercent(val), name]}
                  labelFormatter={(l) => `Round ${l}`}
                />
                <Legend iconType="circle" wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "12px" }} />
                {tiersWithData.includes("S") && <Line type="monotone" dataKey="tierSAccuracy" name="Tier S (GPU Srv)" stroke="#a78bfa" strokeWidth={2} dot={false} activeDot={{ r: 5 }} />}
                {tiersWithData.includes("A") && <Line type="monotone" dataKey="tierAAccuracy" name="Tier A (GPU)" stroke="hsl(var(--chart-1))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} />}
                {tiersWithData.includes("B") && <Line type="monotone" dataKey="tierBAccuracy" name="Tier B (CPU)" stroke="hsl(var(--chart-2))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} />}
                {tiersWithData.includes("C") && <Line type="monotone" dataKey="tierCAccuracy" name="Tier C (Edge)" stroke="hsl(var(--chart-5))" strokeWidth={2} dot={false} activeDot={{ r: 5 }} strokeDasharray="5 3" />}
                {tiersWithData.includes("D") && <Line type="monotone" dataKey="tierDAccuracy" name="Tier D (IoT)" stroke="#fb923c" strokeWidth={1.5} dot={false} activeDot={{ r: 5 }} strokeDasharray="3 2" />}
                <Line type="monotone" dataKey="globalAccuracy" name="Global" stroke="hsl(var(--foreground))" strokeWidth={1.5} dot={false} activeDot={{ r: 5 }} opacity={0.4} strokeDasharray="2 4" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      {/* Algorithm config panel — fully dynamic from Python service */}
      {algoParams.length > 0 && (
        <Card className="border-card-border">
          <CardHeader>
            <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Brain className="h-4 w-4" /> Model & Algorithm Configuration
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {algoParams.map(({ label, value, icon: Icon }) => (
                <div key={label} className="bg-secondary/40 border border-border rounded p-3 hover:border-primary/30 transition-colors" data-testid={`algo-param-${label.toLowerCase().replace(/\s+/g, "-")}`}>
                  <div className="flex items-center gap-1.5 mb-2">
                    <Icon className="h-3 w-3 text-muted-foreground" />
                    <span className="text-[10px] font-mono text-muted-foreground uppercase tracking-wider">{label}</span>
                  </div>
                  <p className="text-xs font-mono text-foreground font-medium leading-snug">{value}</p>
                </div>
              ))}
            </div>
            {flStatus && (
              <div className="mt-3 flex items-center gap-3 text-[10px] font-mono text-muted-foreground bg-secondary/30 border border-border rounded p-2">
                <Database className="h-3 w-3 shrink-0" />
                <span>{flStatus.model_params?.toLocaleString()} params · {flStatus.servers} FL servers · {flStatus.total_clients} clients</span>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
