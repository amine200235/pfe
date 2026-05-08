import { useGetCommunicationCost } from "@workspace/api-client-react";
import { useFlConfig, getTierUi, getTierHex } from "@/hooks/use-fl-config";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatBytes } from "@/lib/utils";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { Radio, ArrowDownToLine } from "lucide-react";

export default function Communication() {
  const { data: costs, isLoading, isError, refetch } = useGetCommunicationCost();
  const { data: flConfig } = useFlConfig();

  if (isLoading) return <LoadingState text="Analyzing bandwidth telemetry..." />;
  if (isError || !costs) return <ErrorState onRetry={() => refetch()} />;

  // Derive present tiers from data (whatever tiers have non-zero bytes)
  const TIER_KEYS = ["S", "A", "B", "C", "D"] as const;
  type TierKey = typeof TIER_KEYS[number];

  const activeTiers = TIER_KEYS.filter((t) =>
    costs.some((c) => (c[`tier${t}` as keyof typeof c] as number) > 0)
  );

  const latestCost = costs.length > 0 ? costs[costs.length - 1] : null;

  const getTierBytes = (tier: TierKey) =>
    latestCost ? ((latestCost[`tier${tier}` as keyof typeof latestCost] as number) ?? 0) : 0;

  // Find the highest-bandwidth and lowest-bandwidth active tiers for ratio card
  const sortedByBw =
    flConfig?.clients
      ? [...new Set(flConfig.clients.map((c) => c.tier))].sort(
          (a, b) => (flConfig.clients.find((c) => c.tier === a)?.bandwidth_mbps ?? 0) -
                    (flConfig.clients.find((c) => c.tier === b)?.bandwidth_mbps ?? 0)
        )
      : activeTiers;

  const highTier = sortedByBw[sortedByBw.length - 1] as TierKey;
  const lowTier  = sortedByBw[0] as TierKey;
  const highBytes = getTierBytes(highTier);
  const lowBytes  = getTierBytes(lowTier);
  const compressionRatio = highBytes > 0 ? ((highBytes - lowBytes) / highBytes) * 100 : 0;

  const totalThisRound = latestCost?.totalBytes ?? Object.values(
    TIER_KEYS.reduce((acc, t) => { acc[t] = getTierBytes(t); return acc; }, {} as Record<string, number>)
  ).reduce((s, v) => s + v, 0);

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Bandwidth Telemetry</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Real model weight transmission costs — {activeTiers.length} active tiers · {costs.length} rounds recorded
          </p>
        </div>
        {totalThisRound > 0 && (
          <Badge variant="outline" className="font-mono text-xs bg-chart-2/10 text-chart-2 border-chart-2/20">
            {formatBytes(totalThisRound)} / round
          </Badge>
        )}
      </div>

      {/* Tier KPI cards — dynamic, only active tiers */}
      <div className={`grid gap-4 grid-cols-1 sm:grid-cols-${Math.min(activeTiers.length, 3)}`}>
        {activeTiers.map((tier) => {
          const ui = getTierUi(tier);
          const bytes = getTierBytes(tier);
          const clientCfg = flConfig?.clients.find((c) => c.tier === tier);
          const isHighest = tier === highTier;

          return (
            <Card key={tier} className={isHighest
              ? "bg-card border-card-border hover:border-primary/50 transition-colors"
              : `border relative overflow-hidden ${ui.bgClass}`
            }>
              {isHighest && <div className="absolute -right-6 -top-6 opacity-10"><ArrowDownToLine className="w-24 h-24" /></div>}
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2 relative z-10">
                <CardTitle className={`text-sm font-medium font-mono ${isHighest ? "text-muted-foreground" : ui.color}`}>
                  Tier {tier} — {ui.label}
                </CardTitle>
                <div className="w-3 h-3 rounded-full" style={{ backgroundColor: getTierHex(tier) }} />
              </CardHeader>
              <CardContent className="relative z-10">
                <div className="text-2xl font-bold font-mono text-foreground">{formatBytes(bytes)}</div>
                <p className={`text-xs mt-1 font-mono ${isHighest ? "text-muted-foreground" : ui.color}`}>
                  {clientCfg
                    ? clientCfg.compression === "none"
                      ? "Raw gradients (float32)"
                      : clientCfg.compression.includes("sparse")
                      ? "INT8 + Top-K sparse"
                      : "INT8 quantized"
                    : "—"
                  }
                </p>
                {clientCfg && (
                  <p className="text-[10px] font-mono text-muted-foreground/70 mt-0.5">
                    {clientCfg.bandwidth_mbps} Mbps link
                  </p>
                )}
              </CardContent>
            </Card>
          );
        })}

        {activeTiers.length >= 2 && (
          <Card className="bg-primary/5 border-primary/30">
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium text-primary font-mono">
                Compression Ratio
              </CardTitle>
              <ArrowDownToLine className="h-4 w-4 text-primary" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold font-mono text-foreground">
                {compressionRatio.toFixed(1)}%
              </div>
              <p className="text-xs text-primary mt-1 font-mono font-bold">
                ↓ Tier {lowTier} vs Tier {highTier}
              </p>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Payload chart */}
      <Card className="border-card-border bg-card">
        <CardHeader>
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Radio className="h-4 w-4" /> Payload Size Per Round (real simulation bytes)
          </CardTitle>
          <CardDescription className="font-mono text-xs">
            Bytes uploaded by each tier per FL training round — sourced from simulation
          </CardDescription>
        </CardHeader>
        <CardContent>
          {costs.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-muted-foreground font-mono text-sm">
              Run the simulation to populate bandwidth data.
            </div>
          ) : (
            <div className="h-[400px] w-full mt-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={costs} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis
                    dataKey="roundNumber"
                    stroke="hsl(var(--muted-foreground))"
                    fontSize={12}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(val) => `R${val}`}
                  />
                  <YAxis
                    stroke="hsl(var(--muted-foreground))"
                    fontSize={12}
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(val) => formatBytes(val, 0)}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "8px", color: "hsl(var(--foreground))", fontFamily: "var(--app-font-mono)" }}
                    itemStyle={{ fontFamily: "var(--app-font-mono)" }}
                    labelStyle={{ color: "hsl(var(--muted-foreground))", marginBottom: "8px", fontFamily: "var(--app-font-mono)" }}
                    formatter={(value: number, name: string) => [
                      formatBytes(value),
                      `Tier ${name.replace("tier", "").toUpperCase()}`,
                    ]}
                    labelFormatter={(label) => `Round ${label}`}
                    cursor={{ fill: "hsl(var(--muted))", opacity: 0.2 }}
                  />
                  <Legend
                    wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "12px" }}
                    formatter={(value) => `Tier ${value.replace("tier", "").toUpperCase()}`}
                  />
                  {activeTiers.map((tier) => (
                    <Bar
                      key={tier}
                      dataKey={`tier${tier}`}
                      name={`tier${tier}`}
                      fill={getTierHex(tier)}
                      fillOpacity={0.85}
                      radius={[4, 4, 0, 0]}
                    />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Bandwidth specs table from config */}
      {flConfig && (
        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider">
              Node Bandwidth Configuration
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto">
              <table className="w-full text-[11px] font-mono">
                <thead>
                  <tr className="text-muted-foreground border-b border-border">
                    {["Client", "Tier", "Bandwidth", "Compression", "Batch", "Sparsify"].map((h) => (
                      <th key={h} className="text-left pb-2 pr-4 font-medium">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {flConfig.clients.map((c) => {
                    const ui = getTierUi(c.tier);
                    return (
                      <tr key={c.id} className="border-b border-border/40 hover:bg-secondary/30 transition-colors">
                        <td className="py-1.5 pr-4 font-semibold text-foreground">{c.id}</td>
                        <td className="py-1.5 pr-4">
                          <Badge variant="outline" className={`${ui.badge} text-[9px] px-1`}>{c.tier}</Badge>
                        </td>
                        <td className={`py-1.5 pr-4 ${ui.color}`}>{c.bandwidth_mbps} Mbps</td>
                        <td className="py-1.5 pr-4 text-muted-foreground">
                          {c.compression === "none" ? "None (float32)" : c.compression.toUpperCase()}
                        </td>
                        <td className="py-1.5 pr-4 text-muted-foreground">{c.batch_size}</td>
                        <td className="py-1.5 pr-4 text-muted-foreground">
                          {c.compression.includes("sparse")
                            ? `Top-${((flConfig.hyperparams?.sparsify_topk_ratio ?? 0.1) * 100).toFixed(0)}%`
                            : "—"
                          }
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
