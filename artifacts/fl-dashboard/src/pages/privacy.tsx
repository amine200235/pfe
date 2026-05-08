import { useGetPrivacyBudget } from "@workspace/api-client-react";
import { useFlConfig } from "@/hooks/use-fl-config";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatNumber } from "@/lib/utils";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { ResponsiveContainer, ComposedChart, Line, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { ShieldAlert, AlertTriangle } from "lucide-react";

export default function Privacy() {
  const { data: budget, isLoading, isError, refetch } = useGetPrivacyBudget();
  const { data: flConfig } = useFlConfig();

  if (isLoading) return <LoadingState text="Calculating differential privacy constraints..." />;
  if (isError || !budget) return <ErrorState onRetry={() => refetch()} />;

  const currentTotal = budget.length > 0 ? budget[budget.length - 1].cumulativeEpsilon : 0;
  // Budget limit comes from Python config — no more hardcoded 10.0
  const budgetLimit = flConfig?.privacy_budget_limit ?? 10.0;
  const delta = flConfig?.hyperparams?.delta ?? 1e-5;
  const sigma = flConfig?.hyperparams?.sigma ?? 0.5;
  const cClip = flConfig?.hyperparams?.c_clip ?? 1.0;
  const percentUsed = (currentTotal / budgetLimit) * 100;

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Privacy Ledger</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">
          Differential Privacy budget tracking — DP-SGD (σ={sigma}, C={cClip}, δ={delta?.toExponential(0) ?? "1e-5"})
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <Card className="border-card-border bg-card col-span-1 md:col-span-2">
          <CardHeader className="pb-2">
            <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <ShieldAlert className="h-4 w-4" /> Global Epsilon (ε) Consumption
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-[300px] w-full mt-4">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={budget} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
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
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    stroke="hsl(var(--muted-foreground))"
                    fontSize={12}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "8px", color: "hsl(var(--foreground))", fontFamily: "var(--app-font-mono)" }}
                    itemStyle={{ fontFamily: "var(--app-font-mono)" }}
                    labelStyle={{ color: "hsl(var(--muted-foreground))", marginBottom: "8px", fontFamily: "var(--app-font-mono)" }}
                    formatter={(value: number, name: string) => [formatNumber(value, 3), name]}
                    labelFormatter={(label) => `Round ${label}`}
                  />
                  <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "12px" }} />
                  <Bar
                    yAxisId="right"
                    dataKey="epsilonSpentThisRound"
                    name="Spent This Round"
                    fill="hsl(var(--primary))"
                    fillOpacity={0.3}
                    radius={[2, 2, 0, 0]}
                  />
                  <Line
                    yAxisId="left"
                    type="stepAfter"
                    dataKey="cumulativeEpsilon"
                    name="Cumulative ε"
                    stroke="hsl(var(--privacy))"
                    strokeWidth={3}
                    dot={false}
                    activeDot={{ r: 6, fill: "hsl(var(--privacy))", stroke: "hsl(var(--background))", strokeWidth: 2 }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card className="border-card-border bg-secondary/20 flex flex-col">
          <CardHeader>
            <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider">Budget Status</CardTitle>
            <CardDescription className="font-mono text-xs">
              Total allowable ε: {budgetLimit.toFixed(1)} · δ = {delta?.toExponential(0) ?? "1e-5"}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 flex flex-col justify-center">
            <div className="text-center mb-6">
              <div className="text-5xl font-bold font-mono text-privacy mb-2">
                {formatNumber(currentTotal, 2)}
              </div>
              <p className="text-sm text-muted-foreground font-mono">ε Consumed</p>
            </div>

            <div className="space-y-2 w-full">
              <div className="flex justify-between text-xs font-mono text-muted-foreground">
                <span>0.0</span>
                <span>{budgetLimit.toFixed(1)}</span>
              </div>
              <div className="h-3 w-full bg-secondary rounded-full overflow-hidden border border-border">
                <div
                  className={`h-full transition-all duration-1000 ${percentUsed > 80 ? "bg-destructive" : percentUsed > 50 ? "bg-loss" : "bg-privacy"}`}
                  style={{ width: `${Math.min(percentUsed, 100)}%` }}
                />
              </div>
              <p className="text-xs text-right font-mono mt-1 text-muted-foreground">
                {percentUsed.toFixed(1)}% utilized
              </p>
            </div>

            {/* DP-SGD parameters panel */}
            <div className="mt-4 grid grid-cols-2 gap-2 text-[10px] font-mono">
              {[
                { label: "Noise σ",   value: sigma },
                { label: "Clip C",    value: cClip },
                { label: "Rounds",    value: budget.length },
                { label: "Budget ε",  value: budgetLimit.toFixed(1) },
              ].map(({ label, value }) => (
                <div key={label} className="border border-border rounded p-1.5 bg-secondary/30">
                  <p className="text-muted-foreground">{label}</p>
                  <p className="font-bold text-foreground">{value}</p>
                </div>
              ))}
            </div>

            {percentUsed > 80 && (
              <div className="mt-4 p-3 bg-destructive/10 border border-destructive/20 rounded flex items-start gap-2 text-destructive">
                <AlertTriangle className="h-4 w-4 mt-0.5 flex-shrink-0" />
                <p className="text-xs font-mono leading-tight">CRITICAL: Privacy budget near depletion. Model training may halt to preserve differential privacy guarantees.</p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
