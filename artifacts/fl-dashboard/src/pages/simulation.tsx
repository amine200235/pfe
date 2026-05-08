import { useState, useEffect, useRef, useCallback } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatPercent, formatNumber, cn } from "@/lib/utils";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, BarChart, Bar,
} from "recharts";
import {
  Play, RotateCcw, Brain, Server, ShieldAlert, Activity,
  Wifi, WifiOff, Loader2, Terminal, Zap, Lock, Database,
  AlertTriangle, CheckCircle2, Radio, ArrowRightLeft,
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
  bytes_total?: number;
}

interface ServerInfo {
  id: number;
  name: string;
  role: string;
  status: string;
  clients: string[];
  aggregation_ms: number;
  failover_count: number;
}

interface SimStatus {
  status: "idle" | "running" | "complete" | "error";
  current_round: number;
  total_rounds: number;
  rounds: RoundSummary[];
  client_statuses: Record<string, string>;
  client_bytes: Record<string, number>;
  client_accuracies: Record<string, number | null>;
  servers: ServerInfo[];
  server_event: string | null;
  model_params: number;
  architecture: string;
  fl_strategy: string;
  privacy: string;
  quantisation: string;
  dataset: string;
  total_clients: number;
  tiers: string;
  error?: string;
}

interface LogEntry { ts: string; level: "info" | "success" | "warn" | "error"; msg: string }

// ─────────────────────────────────────────────────────────────────────────────
// Client definitions (8 clients, 5 tiers)
// ─────────────────────────────────────────────────────────────────────────────

const CLIENT_DEFS = [
  { id: "client_7", tier: "S", label: "Hospital 7", server: 0, specs: "2.0 CPU · 4G · batch 32 · 5 epochs" },
  { id: "client_1", tier: "A", label: "Hospital 1", server: 0, specs: "1.0 CPU · 1G · batch 16" },
  { id: "client_2", tier: "A", label: "Hospital 2", server: 0, specs: "1.0 CPU · 1G · batch 16" },
  { id: "client_3", tier: "B", label: "Hospital 3", server: 0, specs: "0.75 CPU · 768M · stem frozen" },
  { id: "client_4", tier: "B", label: "Hospital 4", server: 1, specs: "0.75 CPU · 768M · stem frozen" },
  { id: "client_5", tier: "C", label: "Hospital 5", server: 1, specs: "0.5 CPU · 384M · INT8" },
  { id: "client_6", tier: "C", label: "Hospital 6", server: 1, specs: "0.5 CPU · 384M · INT8 · drops R28" },
  { id: "client_8", tier: "D", label: "Hospital 8", server: 1, specs: "0.25 CPU · 128M · LightCNN · sparse · 1.5 Mbps" },
];

const TIER_META: Record<string, { color: string; badge: string; label: string }> = {
  S: { color: "text-purple-400",  badge: "bg-purple-400/10 text-purple-400 border-purple-400/20",  label: "GPU Server" },
  A: { color: "text-chart-1",     badge: "bg-chart-1/10 text-chart-1 border-chart-1/20",           label: "GPU WS" },
  B: { color: "text-chart-2",     badge: "bg-chart-2/10 text-chart-2 border-chart-2/20",           label: "CPU WS" },
  C: { color: "text-chart-5",     badge: "bg-chart-5/10 text-chart-5 border-chart-5/20",           label: "Edge INT8" },
  D: { color: "text-orange-400",  badge: "bg-orange-400/10 text-orange-400 border-orange-400/20",  label: "Ultra-Edge" },
};

const SERVER_COLORS = ["hsl(var(--chart-1))", "hsl(var(--chart-2))"];

// ─────────────────────────────────────────────────────────────────────────────
// Sub-components
// ─────────────────────────────────────────────────────────────────────────────

function ClientCard({ def, status, accuracy, bytes }: {
  def: typeof CLIENT_DEFS[0];
  status: string;
  accuracy: number | null;
  bytes: number;
}) {
  const isTraining    = status === "training";
  const isDisconnected= status === "disconnected" || status === "dropout";
  const isConnected   = status === "connected";
  const meta = TIER_META[def.tier] ?? TIER_META["B"];

  return (
    <div className={cn(
      "rounded border p-2.5 transition-all duration-500 text-left",
      isTraining     && "border-primary/50 bg-primary/5 shadow-[0_0_10px_rgba(59,130,246,0.12)]",
      isConnected    && "border-accuracy/30 bg-accuracy/5",
      isDisconnected && "border-destructive/30 bg-destructive/5 opacity-50",
      !isTraining && !isConnected && !isDisconnected && "border-border bg-secondary/20",
    )}>
      <div className="flex items-center justify-between mb-1">
        <div className="flex items-center gap-1.5">
          <Server className={cn("h-3 w-3 shrink-0",
            isTraining ? "text-primary animate-pulse" : isConnected ? "text-accuracy" :
            isDisconnected ? "text-destructive" : "text-muted-foreground"
          )} />
          <span className="font-mono text-[11px] font-semibold">{def.id}</span>
        </div>
        <Badge variant="outline" className={cn("text-[9px] px-1 py-0", meta.badge)}>
          T{def.tier}
        </Badge>
      </div>
      <p className="font-mono text-[9px] text-muted-foreground mb-1.5 leading-tight">{def.specs}</p>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1">
          {isTraining     && <><Loader2 className="h-2.5 w-2.5 text-primary animate-spin" /><span className="text-[9px] font-mono text-primary">training</span></>}
          {isConnected    && <><Wifi    className="h-2.5 w-2.5 text-accuracy" /><span className="text-[9px] font-mono text-accuracy">{accuracy !== null ? formatPercent(accuracy) : "ok"}</span></>}
          {isDisconnected && <><WifiOff className="h-2.5 w-2.5 text-destructive" /><span className="text-[9px] font-mono text-destructive">offline</span></>}
          {!isTraining && !isConnected && !isDisconnected && <span className="text-[9px] font-mono text-muted-foreground">idle</span>}
        </div>
        {bytes > 0 && (
          <span className="text-[9px] font-mono text-muted-foreground/60">
            {bytes > 1024 ? `${(bytes / 1024).toFixed(0)}KB` : `${bytes}B`}↑
          </span>
        )}
      </div>
    </div>
  );
}

function ServerCard({ server }: { server: ServerInfo }) {
  const isOnline   = server.status === "online";
  const isRecovery = server.status === "recovery";
  const isFailed   = server.status === "failed";
  const isPrimary  = server.role === "primary";

  return (
    <div className={cn(
      "rounded border p-3 transition-all duration-700",
      isFailed   && "border-destructive/40 bg-destructive/5",
      isRecovery && "border-loss/40 bg-loss/5",
      isOnline && isPrimary   && "border-primary/30 bg-primary/5",
      isOnline && !isPrimary  && "border-accuracy/20 bg-accuracy/5",
    )}>
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-1.5">
          <Database className={cn("h-3.5 w-3.5",
            isFailed ? "text-destructive" : isRecovery ? "text-loss" :
            isPrimary ? "text-primary" : "text-accuracy"
          )} />
          <span className="font-mono text-xs font-semibold">{server.name}</span>
        </div>
        <div className="flex items-center gap-1">
          <Badge variant="outline" className={cn("text-[9px] px-1.5",
            isPrimary ? "bg-primary/10 text-primary border-primary/20" : "bg-muted text-muted-foreground"
          )}>
            {server.role}
          </Badge>
          <Badge variant="outline" className={cn("text-[9px] px-1.5",
            isFailed ? "bg-destructive/10 text-destructive border-destructive/20" :
            isRecovery ? "bg-loss/10 text-loss border-loss/20" :
            "bg-accuracy/10 text-accuracy border-accuracy/20"
          )}>
            {isFailed ? "FAILED" : isRecovery ? "RECOVERY" : "ONLINE"}
          </Badge>
        </div>
      </div>
      <div className="text-[10px] font-mono text-muted-foreground space-y-0.5">
        <div>Clients: {server.clients.join(", ")}</div>
        <div className="flex items-center gap-3">
          <span>Agg: {server.aggregation_ms.toFixed(0)}ms</span>
          {server.failover_count > 0 && <span className="text-loss">⚡ {server.failover_count} failover</span>}
        </div>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page
// ─────────────────────────────────────────────────────────────────────────────

export default function Simulation() {
  const [status, setStatus]           = useState<SimStatus | null>(null);
  const [rounds, setRounds]           = useState<RoundSummary[]>([]);
  const [clientStatuses, setClientStatuses] = useState<Record<string, string>>(
    Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, "idle"]))
  );
  const [clientBytes, setClientBytes] = useState<Record<string, number>>(
    Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, 0]))
  );
  const [clientAccuracies, setClientAccuracies] = useState<Record<string, number | null>>(
    Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, null]))
  );
  const [servers, setServers]         = useState<ServerInfo[]>([]);
  const [log, setLog]                 = useState<LogEntry[]>([]);
  const [connected, setConnected]     = useState(false);
  const [isStarting, setIsStarting]   = useState(false);
  const [isResetting, setIsResetting] = useState(false);

  const logRef = useRef<HTMLDivElement>(null);

  const addLog = useCallback((level: LogEntry["level"], msg: string) => {
    const ts = new Date().toLocaleTimeString("en-US", { hour12: false });
    setLog((prev) => [...prev.slice(-299), { ts, level, msg }]);
  }, []);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log]);

  // Initial fetch
  useEffect(() => {
    fetch("/fl/status").then((r) => r.json()).then((data: SimStatus) => {
      setStatus(data);
      if (data.rounds?.length) setRounds(data.rounds);
      if (data.client_statuses) setClientStatuses(data.client_statuses);
      if (data.client_bytes)    setClientBytes(data.client_bytes);
      if (data.servers)         setServers(data.servers);
    }).catch(() => addLog("error", "Cannot reach Python FL service at /fl"));
  }, [addLog]);

  // SSE
  useEffect(() => {
    const es = new EventSource("/fl/stream");
    es.onopen  = () => { setConnected(true);  addLog("info", "Connected to Python FL service (SSE)"); };
    es.onerror = () => { setConnected(false); addLog("warn", "SSE connection lost — retrying..."); };

    es.onmessage = (e) => {
      try {
        const { type, data } = JSON.parse(e.data);
        switch (type) {
          case "snapshot":
            setStatus((prev) => ({ ...prev, ...data } as SimStatus));
            if (data.rounds?.length)        setRounds(data.rounds);
            if (data.client_statuses)       setClientStatuses(data.client_statuses);
            if (data.client_bytes)          setClientBytes(data.client_bytes);
            if (data.client_accuracies)     setClientAccuracies(data.client_accuracies);
            if (data.servers)               setServers(data.servers);
            break;

          case "simulation_started":
            setRounds([]);
            setClientBytes(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, 0])));
            setClientAccuracies(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, null])));
            addLog("success", `Simulation started — ${data.clients} clients · ${data.servers} servers · PyTorch ${data.torch_version ?? ""}`);
            break;

          case "round_started":
            if (data.client_statuses) setClientStatuses(data.client_statuses);
            if (data.servers) setServers(data.servers);
            if (data.server_event) addLog("warn", `⚡ SERVER EVENT: ${data.server_event}`);
            addLog("info", `[R${data.round}] Round started — ${data.active_clients.length} clients`);
            break;

          case "client_done":
            setClientStatuses((prev) => ({ ...prev, [data.client_id]: data.dropout ? "dropout" : "connected" }));
            if (data.accuracy !== null)
              setClientAccuracies((prev) => ({ ...prev, [data.client_id]: data.accuracy }));
            if (data.bytes_up)
              setClientBytes((prev) => ({ ...prev, [data.client_id]: (prev[data.client_id] ?? 0) + data.bytes_up }));
            addLog(data.dropout ? "warn" : "info",
              data.dropout
                ? `[R${data.round}] ${data.client_id} — DROPPED OUT (intermittent connectivity)`
                : `[R${data.round}] ${data.client_id} (T${data.tier} → srv${data.server_id}) ` +
                  `acc=${data.accuracy !== null ? formatPercent(data.accuracy) : "—"} ` +
                  `loss=${data.loss !== null ? formatNumber(data.loss, 4) : "—"} ` +
                  `${data.bytes_up ? `↑${(data.bytes_up / 1024).toFixed(1)}KB` : ""} ` +
                  `${data.sparsity !== null && data.sparsity !== undefined ? `sparse=${formatPercent(data.sparsity)}` : ""}`
            );
            break;

          case "round_complete":
            if (data.client_statuses)   setClientStatuses(data.client_statuses);
            if (data.client_accuracies) setClientAccuracies(data.client_accuracies);
            if (data.servers)           setServers(data.servers);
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
                bytes_total: data.bytes_total,
              };
              if (idx >= 0) next[idx] = entry; else next.push(entry);
              return next;
            });
            setStatus((prev) => prev ? { ...prev, current_round: data.round } : prev);
            addLog("success",
              `[R${data.round}] Global agg — acc=${formatPercent(data.global_accuracy)} ` +
              `loss=${formatNumber(data.global_loss, 4)} Σε=${formatNumber(data.cumulative_epsilon, 3)} ` +
              `↑${((data.bytes_total ?? 0) / 1024).toFixed(0)}KB`
            );
            break;

          case "simulation_complete":
            setStatus((prev) => prev ? { ...prev, status: "complete" } : prev);
            setIsStarting(false);
            addLog("success", `Training complete — final acc=${formatPercent(data.final_accuracy)} Σε=${formatNumber(data.cumulative_epsilon, 3)}`);
            break;

          case "simulation_error":
            setStatus((prev) => prev ? { ...prev, status: "error", error: data.error } : prev);
            setIsStarting(false);
            addLog("error", `Error: ${data.error}`);
            break;
        }
      } catch { /* parse error */ }
    };
    return () => es.close();
  }, [addLog]);

  const handleStart = async () => {
    setIsStarting(true);
    setRounds([]);
    addLog("info", "Initiating dual-server heterogeneous FL simulation (PyTorch)...");
    try {
      const r = await fetch("/fl/simulate", { method: "POST" });
      const d = await r.json();
      if (!r.ok) { addLog("error", d.error ?? "Failed to start"); setIsStarting(false); }
    } catch { addLog("error", "Cannot reach Python service"); setIsStarting(false); }
  };

  const handleReset = async () => {
    setIsResetting(true);
    try {
      await fetch("/fl/reset", { method: "POST" });
      setRounds([]);
      setClientStatuses(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, "idle"])));
      setClientBytes(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, 0])));
      setClientAccuracies(Object.fromEntries(CLIENT_DEFS.map((c) => [c.id, null])));
      setLog([]);
      setStatus((prev) => prev ? { ...prev, status: "idle", current_round: 0, rounds: [] } : prev);
      addLog("info", "Reset");
    } finally { setIsResetting(false); }
  };

  const simRunning  = status?.status === "running";
  const simComplete = status?.status === "complete";
  const simError    = status?.status === "error";
  const progress    = rounds.length / 30;
  const latestRound = rounds[rounds.length - 1];

  // Bandwidth chart data — bytes per round (last 10)
  const bwData = rounds.slice(-10).map((r) => ({
    round: `R${r.round_number}`,
    kb: Math.round((r.bytes_total ?? 0) / 1024),
  }));

  return (
    <div className="space-y-5 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      {/* Header */}
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Live FL Simulation</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Dual-server · 8 heterogeneous clients · Tiers S/A/B/C/D · PyTorch FedProx + DP-SGD
          </p>
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <Badge variant="outline" className={cn("font-mono text-xs", connected
            ? "bg-accuracy/10 text-accuracy border-accuracy/20"
            : "bg-muted text-muted-foreground")}>
            <span className={cn("w-1.5 h-1.5 rounded-full mr-1.5 inline-block",
              connected ? "bg-accuracy animate-pulse" : "bg-muted-foreground")} />
            {connected ? "Python SSE" : "Connecting..."}
          </Badge>
          {simRunning && (
            <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20 font-mono text-xs">
              <Loader2 className="h-3 w-3 mr-1 animate-spin" />
              R{status.current_round} / 30
            </Badge>
          )}
          {simComplete && <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20 font-mono text-xs">Complete</Badge>}
        </div>
      </div>

      {/* Controls + Model info */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card className="border-card-border">
          <CardHeader className="pb-3">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Zap className="h-3.5 w-3.5" /> Controls
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex gap-2">
              <Button onClick={handleStart} disabled={simRunning || isStarting} className="font-mono">
                {isStarting || simRunning
                  ? <><Loader2 className="h-4 w-4 mr-2 animate-spin" />Training...</>
                  : <><Play className="h-4 w-4 mr-2" />Start Training</>}
              </Button>
              <Button variant="outline" onClick={handleReset} disabled={simRunning || isResetting} className="font-mono">
                <RotateCcw className="h-4 w-4 mr-2" />Reset
              </Button>
            </div>
            <div className="space-y-1">
              <div className="flex justify-between text-xs font-mono text-muted-foreground">
                <span>Round {rounds.length} / 30</span>
                <span>{(progress * 100).toFixed(0)}%</span>
              </div>
              <div className="h-2 w-full bg-secondary rounded-full overflow-hidden border border-border">
                <div className={cn("h-full rounded-full transition-all duration-700",
                  simError ? "bg-destructive" : simComplete ? "bg-accuracy" : "bg-primary"
                )} style={{ width: `${progress * 100}%` }} />
              </div>
            </div>
            {simError && <p className="text-xs font-mono text-destructive bg-destructive/10 border border-destructive/20 rounded p-2">{status?.error}</p>}
            {latestRound && (
              <div className="grid grid-cols-4 gap-1.5">
                {[
                  { l: "Accuracy",  v: formatPercent(latestRound.global_accuracy),        c: "text-accuracy" },
                  { l: "Loss",      v: formatNumber(latestRound.global_loss, 4),           c: "text-loss" },
                  { l: "Σε",        v: formatNumber(latestRound.cumulative_epsilon, 3),    c: "text-privacy" },
                  { l: "↑KB",       v: ((latestRound.bytes_total ?? 0) / 1024).toFixed(0),c: "text-chart-2" },
                ].map(({ l, v, c }) => (
                  <div key={l} className="bg-secondary/50 rounded p-1.5 text-center border border-border">
                    <p className="text-[9px] font-mono text-muted-foreground">{l}</p>
                    <p className={`text-xs font-bold font-mono ${c}`}>{v}</p>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="border-card-border">
          <CardHeader className="pb-3">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Brain className="h-3.5 w-3.5" /> Model / Algo Config
            </CardTitle>
          </CardHeader>
          <CardContent>
            {status ? (
              <div className="space-y-1.5 text-[11px] font-mono">
                {[
                  { icon: Brain,         label: "Architecture", value: status.architecture },
                  { icon: Activity,      label: "Strategy",     value: status.fl_strategy },
                  { icon: Lock,          label: "Privacy",      value: status.privacy },
                  { icon: Zap,           label: "Compression",  value: status.quantisation },
                  { icon: Server,        label: "Dataset",      value: status.dataset },
                  { icon: ArrowRightLeft,label: "Tiers",        value: status.tiers ?? "S/A/B/C/D" },
                ].map(({ icon: Icon, label, value }) => (
                  <div key={label} className="flex items-start gap-1.5">
                    <Icon className="h-3 w-3 text-muted-foreground mt-0.5 shrink-0" />
                    <span className="text-muted-foreground shrink-0">{label}:</span>
                    <span className="text-foreground break-all leading-tight">{value ?? "—"}</span>
                  </div>
                ))}
              </div>
            ) : <p className="text-xs font-mono text-muted-foreground">Starting Python service...</p>}
          </CardContent>
        </Card>
      </div>

      {/* Dual server status */}
      <Card className="border-card-border">
        <CardHeader className="pb-3">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Database className="h-3.5 w-3.5" /> Federated Servers — Dual-Server Architecture
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {servers.length > 0
              ? servers.map((srv) => <ServerCard key={srv.id} server={srv} />)
              : [0, 1].map((i) => (
                  <div key={i} className="rounded border border-border p-3 bg-secondary/20">
                    <div className="flex items-center gap-2 mb-1">
                      <Database className="h-3.5 w-3.5 text-muted-foreground" />
                      <span className="font-mono text-xs text-muted-foreground">Server-{i}</span>
                    </div>
                    <p className="text-[10px] font-mono text-muted-foreground">Waiting for simulation...</p>
                  </div>
                ))
            }
          </div>
          <div className="mt-3 flex items-center gap-2 text-[10px] font-mono text-muted-foreground bg-secondary/30 border border-border rounded p-2">
            <Radio className="h-3 w-3 shrink-0" />
            Hierarchical FL: Server-0 (Tier S/A/B) → Server-1 (Tier B/C/D) → Global Aggregation
          </div>
        </CardContent>
      </Card>

      {/* Client grid — 8 clients */}
      <Card className="border-card-border">
        <CardHeader className="pb-3">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Server className="h-3.5 w-3.5" /> Hospital Nodes (8 clients · 5 tiers)
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {CLIENT_DEFS.map((def) => (
              <ClientCard
                key={def.id}
                def={def}
                status={clientStatuses[def.id] ?? "idle"}
                accuracy={clientAccuracies[def.id] ?? null}
                bytes={clientBytes[def.id] ?? 0}
              />
            ))}
          </div>
          <div className="mt-3 flex flex-wrap gap-2">
            {Object.entries(TIER_META).map(([tier, meta]) => (
              <div key={tier} className="flex items-center gap-1 text-[10px] font-mono">
                <span className={cn("font-bold", meta.color)}>T{tier}</span>
                <span className="text-muted-foreground">{meta.label}</span>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Live convergence chart */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Activity className="h-3.5 w-3.5" /> Real-Time Convergence
          </CardTitle>
        </CardHeader>
        <CardContent>
          {rounds.length === 0 ? (
            <div className="h-[240px] flex items-center justify-center text-muted-foreground font-mono text-sm">
              {simRunning ? <><Loader2 className="h-4 w-4 mr-2 animate-spin" />Waiting for first round...</> : "Start training to see live chart"}
            </div>
          ) : (
            <div className="h-[240px] w-full mt-1">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rounds} margin={{ top: 5, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="round_number" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} tickFormatter={(v) => `R${v}`} />
                  <YAxis yAxisId="l" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} domain={[0, 1]} />
                  <YAxis yAxisId="r" orientation="right" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} domain={[0, "auto"]} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                    formatter={(v: number, n: string) => n === "Accuracy" ? [formatPercent(v), n] : [formatNumber(v, 4), n]}
                    labelFormatter={(l) => `Round ${l}`}
                  />
                  <Legend wrapperStyle={{ fontFamily: "var(--app-font-mono)", fontSize: "11px" }} />
                  <Line yAxisId="l" type="monotone" dataKey="global_accuracy" name="Accuracy" stroke="hsl(var(--accuracy))" strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
                  <Line yAxisId="r" type="monotone" dataKey="global_loss"     name="Loss"     stroke="hsl(var(--loss))"     strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line yAxisId="r" type="monotone" dataKey="cumulative_epsilon" name="Σε"    stroke="hsl(var(--privacy))"  strokeWidth={1.5} dot={false} strokeDasharray="4 2" isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Communication bandwidth chart */}
      {bwData.length > 0 && (
        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <Radio className="h-3.5 w-3.5" /> Communication Cost (KB / round — last 10)
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="h-[160px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bwData} margin={{ top: 5, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" vertical={false} />
                  <XAxis dataKey="round" stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} />
                  <YAxis stroke="hsl(var(--muted-foreground))" fontSize={10} tickLine={false} axisLine={false} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                    formatter={(v: number) => [`${v} KB`, "Upload"]}
                  />
                  <Bar dataKey="kb" name="KB" fill="hsl(var(--chart-2))" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Training log */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Terminal className="h-3.5 w-3.5" /> Training Log
            <span className="ml-auto text-muted-foreground/50 font-normal">{log.length} entries</span>
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div ref={logRef} className="h-56 overflow-y-auto font-mono text-[11px] space-y-0.5 bg-background/50 rounded border border-border p-2">
            {log.length === 0
              ? <p className="text-muted-foreground/50">Waiting for events...</p>
              : log.map((e, i) => (
                  <div key={i} className={cn("flex gap-2",
                    e.level === "success" && "text-accuracy",
                    e.level === "error"   && "text-destructive",
                    e.level === "warn"    && "text-loss",
                    e.level === "info"    && "text-muted-foreground",
                  )}>
                    <span className="text-muted-foreground/40 shrink-0">{e.ts}</span>
                    <span className="break-all">{e.msg}</span>
                  </div>
                ))
            }
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
