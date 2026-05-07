import { useGetCommunicationCost } from "@workspace/api-client-react";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatBytes } from "@/lib/utils";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { Radio, ArrowDownToLine } from "lucide-react";

export default function Communication() {
  const { data: costs, isLoading, isError, refetch } = useGetCommunicationCost();

  if (isLoading) return <LoadingState text="Analyzing bandwidth telemetry..." />;
  if (isError || !costs) return <ErrorState onRetry={() => refetch()} />;

  const latestCost = costs.length > 0 ? costs[costs.length - 1] : { tierA: 0, tierB: 0, tierC: 0 };
  const maxCost = Math.max(latestCost.tierA, latestCost.tierB, latestCost.tierC);
  const compressionRatioAtoC = latestCost.tierA > 0 ? ((latestCost.tierA - latestCost.tierC) / latestCost.tierA) * 100 : 0;

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Bandwidth Telemetry</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">Model weight transmission costs across heterogeneous hospital networks.</p>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Tier A (High Bandwidth)</CardTitle>
            <div className="w-3 h-3 rounded-full bg-chart-1" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{formatBytes(latestCost.tierA)}</div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">Raw gradients</p>
          </CardContent>
        </Card>
        
        <Card className="bg-card border-card-border hover:border-primary/50 transition-colors">
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="text-sm font-medium text-muted-foreground font-mono">Tier B (Med Bandwidth)</CardTitle>
            <div className="w-3 h-3 rounded-full bg-chart-2" />
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold font-mono text-foreground">{formatBytes(latestCost.tierB)}</div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">fp16 quantized</p>
          </CardContent>
        </Card>

        <Card className="bg-primary/5 border-primary/30 relative overflow-hidden">
          <div className="absolute -right-6 -top-6 text-primary/10">
            <ArrowDownToLine className="w-32 h-32" />
          </div>
          <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2 relative z-10">
            <CardTitle className="text-sm font-medium text-primary font-mono">Tier C (Low Bandwidth)</CardTitle>
            <div className="w-3 h-3 rounded-full bg-chart-5" />
          </CardHeader>
          <CardContent className="relative z-10">
            <div className="text-2xl font-bold font-mono text-foreground">{formatBytes(latestCost.tierC)}</div>
            <p className="text-xs text-primary mt-1 font-mono font-bold">
              ↓ {compressionRatioAtoC.toFixed(1)}% vs Tier A
            </p>
          </CardContent>
        </Card>
      </div>

      <Card className="border-card-border bg-card">
        <CardHeader>
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Radio className="h-4 w-4" /> Payload Size Per Round
          </CardTitle>
          <CardDescription className="font-mono text-xs">Visualizing compression impact over time</CardDescription>
        </CardHeader>
        <CardContent>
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
                  contentStyle={{ backgroundColor: 'hsl(var(--popover))', borderColor: 'hsl(var(--border))', borderRadius: '8px', color: 'hsl(var(--foreground))', fontFamily: 'var(--app-font-mono)' }}
                  itemStyle={{ fontFamily: 'var(--app-font-mono)' }}
                  labelStyle={{ color: 'hsl(var(--muted-foreground))', marginBottom: '8px', fontFamily: 'var(--app-font-mono)' }}
                  formatter={(value: number, name: string) => [formatBytes(value), name.replace('tier', 'Tier ')]}
                  labelFormatter={(label) => `Round ${label}`}
                  cursor={{ fill: 'hsl(var(--muted))', opacity: 0.2 }}
                />
                <Legend wrapperStyle={{ fontFamily: 'var(--app-font-mono)', fontSize: '12px' }} formatter={(value) => value.replace('tier', 'Tier ')} />
                <Bar dataKey="tierA" name="Tier A" fill="hsl(var(--chart-1))" radius={[4, 4, 0, 0]} />
                <Bar dataKey="tierB" name="Tier B" fill="hsl(var(--chart-2))" radius={[4, 4, 0, 0]} />
                <Bar dataKey="tierC" name="Tier C" fill="hsl(var(--chart-5))" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
