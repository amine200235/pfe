import { useGetMetricsSummary, useGetAccuracyOverRounds, getGetMetricsSummaryQueryKey, getGetAccuracyOverRoundsQueryKey } from "@workspace/api-client-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatNumber, formatPercent } from "@/lib/utils";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { Activity, ShieldAlert, Users, Zap, TrendingUp, TrendingDown } from "lucide-react";

export default function Dashboard() {
  const { data: summary, isLoading: isLoadingSummary, isError: isErrorSummary, refetch: refetchSummary } = useGetMetricsSummary();
  const { data: accuracyData, isLoading: isLoadingAccuracy, isError: isErrorAccuracy, refetch: refetchAccuracy } = useGetAccuracyOverRounds();

  if (isLoadingSummary || isLoadingAccuracy) return <LoadingState text="Loading aggregated telemetry..." />;
  if (isErrorSummary || isErrorAccuracy || !summary || !accuracyData) return <ErrorState onRetry={() => { refetchSummary(); refetchAccuracy(); }} />;

  const currentAccuracy = summary.latestAccuracy;
  const bestAccuracy = summary.bestAccuracy;
  const accuracyDelta = currentAccuracy - bestAccuracy; // if negative, we dropped from best

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Global Telemetry</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">Aggregated federated learning progress and model convergence.</p>
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Global Accuracy</CardTitle>
            <Activity className="h-4 w-4 text-accuracy" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{formatPercent(summary.latestAccuracy)}</div>
            <p className="text-xs text-muted-foreground mt-1 flex items-center gap-1 font-mono">
              {accuracyDelta >= 0 ? (
                <span className="text-accuracy flex items-center"><TrendingUp className="h-3 w-3 mr-1"/> at peak</span>
              ) : (
                <span className="text-loss flex items-center"><TrendingDown className="h-3 w-3 mr-1"/> {formatPercent(Math.abs(accuracyDelta))} below peak</span>
              )}
            </p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Privacy Budget</CardTitle>
            <ShieldAlert className="h-4 w-4 text-privacy" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">ε {formatNumber(summary.totalEpsilonSpent)}</div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">Cumulative DP cost</p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Active Nodes</CardTitle>
            <Users className="h-4 w-4 text-primary" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{summary.totalClientsConnected} <span className="text-sm text-muted-foreground font-sans font-normal">/ 6</span></div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">Participating hospitals</p>
          </CardContent>
        </Card>

        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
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

      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider">Model Convergence (Accuracy & Loss)</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-[400px] w-full mt-4">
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
                <XAxis 
                  dataKey="roundNumber" 
                  stroke="hsl(var(--muted-foreground))" 
                  fontSize={12} 
                  tickLine={false} 
                  axisLine={false}
                  tickFormatter={(val) => `R${val}`}
                />
                <YAxis 
                  yAxisId="left" 
                  stroke="hsl(var(--muted-foreground))" 
                  fontSize={12} 
                  tickLine={false} 
                  axisLine={false} 
                  tickFormatter={(val) => `${(val * 100).toFixed(0)}%`}
                  domain={[0, 1]}
                />
                <YAxis 
                  yAxisId="right" 
                  orientation="right" 
                  stroke="hsl(var(--muted-foreground))" 
                  fontSize={12} 
                  tickLine={false} 
                  axisLine={false} 
                  domain={[0, 'auto']}
                />
                <Tooltip 
                  contentStyle={{ backgroundColor: 'hsl(var(--popover))', borderColor: 'hsl(var(--border))', borderRadius: '8px', color: 'hsl(var(--foreground))', fontFamily: 'var(--app-font-mono)' }}
                  itemStyle={{ fontFamily: 'var(--app-font-mono)' }}
                  labelStyle={{ color: 'hsl(var(--muted-foreground))', marginBottom: '8px', fontFamily: 'var(--app-font-mono)' }}
                  formatter={(value: number, name: string) => {
                    if (name === "Accuracy") return [formatPercent(value), name];
                    return [formatNumber(value, 4), name];
                  }}
                  labelFormatter={(label) => `Round ${label}`}
                />
                <Legend iconType="circle" wrapperStyle={{ fontFamily: 'var(--app-font-mono)', fontSize: '12px' }} />
                <Area 
                  yAxisId="left"
                  type="monotone" 
                  dataKey="globalAccuracy" 
                  name="Accuracy" 
                  stroke="hsl(var(--accuracy))" 
                  fillOpacity={1} 
                  fill="url(#colorAcc)" 
                  strokeWidth={2}
                  activeDot={{ r: 6, fill: 'hsl(var(--accuracy))', stroke: 'hsl(var(--background))', strokeWidth: 2 }}
                />
                <Area 
                  yAxisId="right"
                  type="monotone" 
                  dataKey="globalLoss" 
                  name="Loss" 
                  stroke="hsl(var(--loss))" 
                  fillOpacity={1} 
                  fill="url(#colorLoss)" 
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
