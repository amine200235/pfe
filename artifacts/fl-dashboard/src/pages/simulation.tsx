import { useState, useEffect, useRef, useCallback } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatPercent, formatNumber, cn } from "@/lib/utils";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend,
} from "recharts";
import {
  Play, Square, RotateCcw, Brain, Cpu, Server,
  ShieldAlert, Activity, Wifi, WifiOff, Loader2, Terminal,
  Zap, Lock,
} from "lucide-react";

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

interface RoundSummary {
  round_number: number;
  global_accuracy: number;
  global_loss: number;
  epsilon_spent: number;
  cumulative_epsilon: number;
  duration_seconds: number;
  active_clients: number;
}

interface SimStatus {
  status: "idle" | "running" | "complete" | "error";
  current_round: number;
  total_rounds: number;
  rounds: RoundSummary[];
  client_statuses: Record<string, string>;
  model_params: number;
  architecture: string;
  fl_strategy: string;
  privacy: string;
  quantisation: string;
  dataset: string;
  error?: string;
}

interface LogEntry {
  ts: string;
  level: "info" | "success" | "warn" | "error";
  msg: string;
}

const CLIENT_DEFS = [
  { id: "client_1", tier: "A", label: "Hospital 1", specs: "1.0 CPU · 1G · batch 16" },
  { id: "client_2", tier: "A", label: "Hospital 2", specs: "1.0 CPU · 1G · batch 16" },
  { id: "client_3", tier: "B", label: "Hospital 3", specs: "0.75 CPU · 768M · batch 8" },
  { id: "client_4", tier: "B", label: "Hospital 4", specs: "0.75 CPU · 768M · batch 8" },
  { id: "client_5", tier: "C", label: "Hospital 5", specs: "0.5 CPU · 384M · INT8" },
  { id: "client_6", tier: "C", label: "Hospital 6", specs: "0.5 CPU · 384M · INT8 · drops R28" },
];

const TIER_COLORS: Record<string, string> = {
  A: "hsl(var(--chart-1))",
  B: "hsl(var(--chart-2))",
  C: "hsl(var(--chart-5))",
};

// ─────────────────────────────────────────────────────────────────────────────
// Client Status Card
// ─────────────────────────────────────────────────────────────────────────────

function ClientCard({ def, status }: { def: typeof CLIENT_DEFS[0]; status: string }) {
  const isTraining = status === "training";
  const isDisconnected = status === "disconnected";
  const isConnected = status === "connected";
  const isIdle = status === "idle";

  return (
    <div
      className={cn(
        "rounded border p-3 transition-all duration-500",
        isTraining && "border-primary/50 bg-primary/5 shadow-[0_0_12px_rgba(59,130,246,0.15)]",
        isConnected && "border-accuracy/30 bg-accuracy/5",
        isDisconnected && "border-destructive/30 bg-destructive/5 opacity-50",
        isIdle && "border-border bg-secondary/20",
      )}
      data-testid={`client-card-${def.id}`}
    >
      <div className="flex items-center justify-between mb-1.5">
        <div className="flex items-center gap-1.5">
          <Server className={cn("h-3.5 w-3.5", isTraining && "text-primary animate-pulse", isConnected && "text-accuracy", isDisconnected && "text-destructive", isIdle && "text-muted-foreground")} />
          <span className="font-mono text-xs font-medium text-foreground">{def.id}</span>
        </div>
        <Badge variant="outline" className={cn("text-[9px] px-1.5 py-0",
          def.tier === "A" && "bg-chart-1/10 text-chart-1 border-chart-1/20",
          def.tier === "B" && "bg-chart-2/10 text-chart-2 border-chart-2/20",
          def.tier === "C" && "bg-chart-5/10 text-chart-5 border-chart-5/20",
        )}>Tier {def.tier}</Badge>
      </div>
      <p className="font-mono text-[10px] text-muted-foreground mb-2">{def.specs}</p>
      <div className="flex items-center gap-1">
        {isTraining && <><Loader2 className="h-3 w-3 text-primary animate-spin" /><span className="text-[10px] font-mono text-primary">training</span></>}
        {isConnected && <><Wifi className="h-3 w-3 text-accuracy" /><span className="text-[10px] font-mono text-accuracy">connected</span></>}
        {isDisconnected && <><WifiOff className="h-3 w-3 text-destructive" /><span className="text-[10px] font-mono text-destructive">offline</span></>}
        {isIdle && <><span className="text-[10px] font-mono text-muted-foreground">idle</span></>}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page
// ─────────────────────────────────────────────────────────────────────────────

export default function Simulation() {
  const [status, setStatus] = useState<SimStatus | null>(null);
  const [rounds, setRounds] = useState<RoundSummary[]>([]);
  const [clientStatuses, setClientStatuses] = useState<Record<string, string>>(
    Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, "idle"]))
  );
  const [log, setLog] = useState<LogEntry[]>([]);
  const [connected, setConnected] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [isResetting, setIsResetting] = useState(false);

  const esRef = useRef<EventSource | null>(null);
  const logRef = useRef<HTMLDivElement>(null);

  const addLog = useCallback((level: LogEntry["level"], msg: string) => {
    const ts = new Date().toLocaleTimeString("en-US", { hour12: false });
    setLog((prev) => [...prev.slice(-199), { ts, level, msg }]);
  }, []);

  // Auto-scroll log
  useEffect(() => {
    if (logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [log]);

  // Fetch initial status
  useEffect(() => {
    fetch("/fl/status")
      .then((r) => r.json())
      .then((data) => {
        setStatus(data);
        if (data.rounds?.length) setRounds(data.rounds);
        if (data.client_statuses) setClientStatuses(data.client_statuses);
      })
      .catch(() => addLog("error", "Could not reach Python FL service on /fl"));
  }, [addLog]);

  // SSE connection
  useEffect(() => {
    const es = new EventSource("/fl/stream");
    esRef.current = es;

    es.onopen = () => {
      setConnected(true);
      addLog("info", "Connected to Python FL service (SSE)");
    };
    es.onerror = () => {
      setConnected(false);
      addLog("warn", "SSE connection lost — retrying...");
    };

    es.onmessage = (e) => {
      try {
        const { type, data } = JSON.parse(e.data);

        switch (type) {
          case "snapshot":
            setStatus(data);
            if (data.rounds?.length) setRounds(data.rounds);
            if (data.client_statuses) setClientStatuses(data.client_statuses);
            break;

          case "simulation_started":
            setRounds([]);
            addLog("success", `Simulation started — ${data.total_rounds} rounds · PyTorch + FedProx + DP-SGD`);
            break;

          case "round_started":
            if (data.client_statuses) setClientStatuses(data.client_statuses);
            addLog("info", `[R${data.round}] Round started — clients: ${data.active_clients.join(", ")}`);
            break;

          case "client_done":
            addLog("info",
              `[R${data.round}] ${data.client_id} (Tier ${data.tier}) — ` +
              `acc=${formatPercent(data.accuracy)} loss=${formatNumber(data.loss, 4)} ε=${formatNumber(data.epsilon, 4)}`
            );
            break;

          case "round_complete":
            if (data.client_statuses) setClientStatuses(data.client_statuses);
            setRounds((prev) => {
              const next = [...prev];
              const idx = next.findIndex((r) => r.round_number === data.round);
              const entry: RoundSummary = {
                round_number: data.round,
                global_accuracy: data.global_accuracy,
                global_loss: data.global_loss,
                epsilon_spent: data.epsilon_spent,
                cumulative_epsilon: data.cumulative_epsilon,
                duration_seconds: data.duration_seconds,
                active_clients: data.active_clients,
              };
              if (idx >= 0) next[idx] = entry;
              else next.push(entry);
              return next;
            });
            addLog("success",
              `[R${data.round}] Aggregated — global acc=${formatPercent(data.global_accuracy)} ` +
              `loss=${formatNumber(data.global_loss, 4)} ΣΔε=${formatNumber(data.cumulative_epsilon, 3)}`
            );
            setStatus((prev) => prev ? { ...prev, current_round: data.round } : prev);
            break;

          case "simulation_complete":
            addLog("success", `Training complete — final acc=${formatPercent(data.final_accuracy)} ΣΔε=${formatNumber(data.cumulative_epsilon, 3)}`);
            setStatus((prev) => prev ? { ...prev, status: "complete" } : prev);
            setIsStarting(false);
            break;

          case "simulation_error":
            addLog("error", `Simulation error: ${data.error}`);
            setStatus((prev) => prev ? { ...prev, status: "error", error: data.error } : prev);
            setIsStarting(false);
            break;
        }
      } catch {
        /* ignore parse errors */
      }
    };

    return () => es.close();
  }, [addLog]);

  const handleStart = async () => {
    setIsStarting(true);
    setRounds([]);
    addLog("info", "Initiating PyTorch federated learning simulation...");
    try {
      const r = await fetch("/fl/simulate", { method: "POST" });
      const data = await r.json();
      if (!r.ok) {
        addLog("error", data.error ?? "Failed to start");
        setIsStarting(false);
      }
    } catch (e) {
      addLog("error", "Failed to reach Python service");
      setIsStarting(false);
    }
  };

  const handleReset = async () => {
    setIsResetting(true);
    try {
      await fetch("/fl/reset", { method: "POST" });
      setRounds([]);
      setClientStatuses(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, "idle"])));
      setLog([]);
      setStatus((prev) => prev ? { ...prev, status: "idle", current_round: 0, rounds: [] } : prev);
      addLog("info", "Simulation reset");
    } finally {
      setIsResetting(false);
    }
  };

  const simRunning = status?.status === "running";
  const simComplete = status?.status === "complete";
  const simIdle = !status || status.status === "idle";
  const simError = status?.status === "error";

  const latestRound = rounds[rounds.length - 1];
  const progress = rounds.length / 30;

  return (
    <div className="space-y-5 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      {/* Header */}
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Live FL Simulation</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Real PyTorch training · FedProx · DP-SGD · EfficientNet-B0 style CNN
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant="outline" className={cn(
            "font-mono text-xs",
            connected ? "bg-accuracy/10 text-accuracy border-accuracy/20" : "bg-muted text-muted-foreground",
          )}>
            <span className={cn("w-1.5 h-1.5 rounded-full mr-1.5 inline-block", connected ? "bg-accuracy animate-pulse" : "bg-muted-foreground")} />
            {connected ? "Python SSE" : "Connecting..."}
          </Badge>
          {simRunning && (
            <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20 font-mono text-xs">
              <Loader2 className="h-3 w-3 mr-1 animate-spin" />
              R{status.current_round} / 30
            </Badge>
          )}
          {simComplete && (
            <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20 font-mono text-xs">
              Complete
            </Badge>
          )}
        </div>
      </div>

      {/* Controls + Model info */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card className="border-card-border">
          <CardHeader className="pb-3">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Zap className="h-3.5 w-3.5" /> Simulation Controls
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex items-center gap-3 flex-wrap">
              <Button
                onClick={handleStart}
                disabled={simRunning || isStarting}
                className="font-mono"
                data-testid="button-start-simulation"
              >
                {isStarting || simRunning
                  ? <><Loader2 className="h-4 w-4 mr-2 animate-spin" />Training...</>
                  : <><Play className="h-4 w-4 mr-2" />Start Training</>
                }
              </Button>
              <Button
                variant="outline"
                onClick={handleReset}
                disabled={simRunning || isResetting}
                className="font-mono"
                data-testid="button-reset-simulation"
              >
                <RotateCcw className="h-4 w-4 mr-2" />Reset
              </Button>
            </div>

            {/* Progress bar */}
            <div className="space-y-1">
              <div className="flex justify-between text-xs font-mono text-muted-foreground">
                <span>Round {rounds.length} / 30</span>
                <span>{(progress * 100).toFixed(0)}%</span>
              </div>
              <div className="h-2 w-full bg-secondary rounded-full overflow-hidden border border-border">
                <div
                  className={cn(
                    "h-full rounded-full transition-all duration-700",
                    simError ? "bg-destructive" : simComplete ? "bg-accuracy" : "bg-primary"
                  )}
                  style={{ width: `${progress * 100}%` }}
                />
              </div>
            </div>

            {simError && (
              <p className="text-xs font-mono text-destructive bg-destructive/10 border border-destructive/20 rounded p-2">
                Error: {status?.error}
              </p>
            )}

            {latestRound && (
              <div className="grid grid-cols-3 gap-2 pt-1">
                {[
                  { label: "Accuracy", value: formatPercent(latestRound.global_accuracy), color: "text-accuracy" },
                  { label: "Loss", value: formatNumber(latestRound.global_loss, 4), color: "text-loss" },
                  { label: "Σε", value: formatNumber(latestRound.cumulative_epsilon, 3), color: "text-privacy" },
                ].map(({ label, value, color }) => (
                  <div key={label} className="bg-secondary/50 rounded p-2 text-center border border-border">
                    <p className="text-[10px] font-mono text-muted-foreground mb-0.5">{label}</p>
                    <p className={`text-sm font-bold font-mono ${color}`}>{value}</p>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="border-card-border">
          <CardHeader className="pb-3">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Brain className="h-3.5 w-3.5" /> Python Model Config
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="space-y-2 text-xs font-mono">
              {status && [
                { icon: Brain, label: "Architecture", value: status.architecture },
                { icon: Activity, label: "Strategy", value: status.fl_strategy },
                { icon: Lock, label: "Privacy", value: status.privacy },
                { icon: Cpu, label: "Quantisation", value: status.quantisation },
                { icon: Server, label: "Dataset", value: status.dataset },
                { icon: Zap, label: "Parameters", value: status.model_params ? `${status.model_params.toLocaleString()} weights` : "—" },
              ].map(({ icon: Icon, label, value }) => (
                <div key={label} className="flex items-start gap-2">
                  <Icon className="h-3 w-3 text-muted-foreground mt-0.5 shrink-0" />
                  <span className="text-muted-foreground shrink-0">{label}:</span>
                  <span className="text-foreground break-all">{value ?? "—"}</span>
                </div>
              ))}
              {!status && <p className="text-muted-foreground">Start the Python service to see model info.</p>}
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Client status grid */}
      <Card className="border-card-border">
        <CardHeader className="pb-3">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Server className="h-3.5 w-3.5" /> Hospital Nodes — Live Status
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {CLIENT_DEFS.map((def) => (
              <ClientCard key={def.id} def={def} status={clientStatuses[def.id] ?? "idle"} />
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Live accuracy chart */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Activity className="h-3.5 w-3.5" /> Real-Time Convergence
          </CardTitle>
        </CardHeader>
        <CardContent>
          {rounds.length === 0 ? (
            <div className="h-[260px] flex items-center justify-center text-muted-foreground font-mono text-sm">
              {simRunning ? (
                <><Loader2 className="h-4 w-4 mr-2 animate-spin" /> Waiting for first round to complete...</>
              ) : (
                "Start training to see live convergence chart"
              )}
            </div>
          ) : (
            <div className="h-[260px] w-full mt-2">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rounds} margin={{ top: 5, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="round_number" stroke="hsl(var(--muted-foreground))" fontSize={11} tickLine={false} axisLine={false} tickFormatter={(v) => `R${v}`} />
                  <YAxis yAxisId="left" stroke="hsl(var(--muted-foreground))" fontSize={11} tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} domain={[0, 1]} />
                  <YAxis yAxisId="right" orientation="right" stroke="hsl(var(--muted-foreground))" fontSize={11} tickLine={false} axisLine={false} domain={[0, "auto"]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                    formatter={(val: number, name: string) =>
                      name === "Accuracy" ? [formatPercent(val), name] : [formatNumber(val, 4), name]
                    }
                    labelFormatter={(l) => `Round ${l}`}
                  />
                  <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "11px" }} />
                  <Line yAxisId="left" type="monotone" dataKey="global_accuracy" name="Accuracy" stroke="hsl(var(--accuracy))" strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
                  <Line yAxisId="right" type="monotone" dataKey="global_loss" name="Loss" stroke="hsl(var(--loss))" strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
                  <Line yAxisId="right" type="monotone" dataKey="cumulative_epsilon" name="Cumul. ε" stroke="hsl(var(--privacy))" strokeWidth={1.5} dot={false} strokeDasharray="4 2" isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Training log */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Terminal className="h-3.5 w-3.5" /> Training Log
            <span className="ml-auto text-muted-foreground/50">{log.length} entries</span>
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div
            ref={logRef}
            className="h-52 overflow-y-auto font-mono text-[11px] space-y-0.5 bg-background/50 rounded border border-border p-2"
            data-testid="training-log"
          >
            {log.length === 0 ? (
              <p className="text-muted-foreground/50">Waiting for events...</p>
            ) : (
              log.map((entry, i) => (
                <div key={i} className={cn("flex gap-2",
                  entry.level === "success" && "text-accuracy",
                  entry.level === "error" && "text-destructive",
                  entry.level === "warn" && "text-loss",
                  entry.level === "info" && "text-muted-foreground",
                )}>
                  <span className="text-muted-foreground/40 shrink-0">{entry.ts}</span>
                  <span className="break-all">{entry.msg}</span>
                </div>
              ))
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
