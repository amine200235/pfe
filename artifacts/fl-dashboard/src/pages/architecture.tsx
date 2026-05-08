import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { useFlConfig, getTierUi, type FlClientConfig, type FlServerConfig } from "@/hooks/use-fl-config";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import {
  Database, Server, Globe, ArrowDown, ArrowRight,
  Layers, Zap, Lock, Cpu, Wifi, Brain,
} from "lucide-react";

const SERVER_COLORS: Record<string, string> = {
  primary:   "border-primary/40 bg-primary/5 text-primary",
  secondary: "border-accuracy/40 bg-accuracy/5 text-accuracy",
};

function buildServerDesc(srv: FlServerConfig, clients: FlClientConfig[]): string {
  const avgBw = clients.length > 0
    ? clients.reduce((s, c) => s + c.bandwidth_mbps, 0) / clients.length
    : 0;
  const hasCompression = clients.some((c) => c.compression !== "none");
  const bwLabel = avgBw >= 50 ? "High-bandwidth clients" : "Edge/constrained clients";
  const codecLabel = hasCompression ? "INT8 + Sparse" : "Full CNN";
  const roleLabel = srv.role === "secondary" ? "Fault-tolerant" : "Weighted FedAvg";
  return `${bwLabel} · ${codecLabel} · ${roleLabel}`;
}

export default function Architecture() {
  const { data: flConfig, isLoading, isError, refetch } = useFlConfig();

  if (isLoading) return <LoadingState text="Loading system topology..." />;
  if (isError || !flConfig) return <ErrorState onRetry={() => refetch()} />;

  // ── Servers with their assigned clients ──────────────────────────────────
  const servers = flConfig.servers.map((srv) => {
    const srvClients = flConfig.clients.filter((c) => c.server_id === srv.id);
    return {
      ...srv,
      clientLabels: srvClients.map((c) => `${c.id} (T-${c.tier})`),
      desc: buildServerDesc(srv, srvClients),
      color: SERVER_COLORS[srv.role] ?? "border-border bg-secondary/20 text-foreground",
    };
  });

  // ── Unique tiers with representative config values ────────────────────────
  const uniqueTiers = Array.from(new Set(flConfig.clients.map((c) => c.tier))).sort();
  const tierRows = uniqueTiers.map((tier) => {
    const tierClients = flConfig.clients.filter((c) => c.tier === tier);
    const sample = tierClients[0];
    const ui = getTierUi(tier);
    const hasDp = tier !== "S";
    const compress =
      sample.compression === "none"
        ? "None"
        : sample.compression.includes("sparse")
        ? "INT8 + Sparsify"
        : "INT8";
    const capFrac = flConfig.tier_capabilities[tier] ?? sample.capability;
    return {
      tier,
      ui,
      label: ui.label,
      model: sample.model_variant,
      batch: sample.batch_size,
      epochs: sample.local_epochs,
      dp: hasDp ? `DP-SGD σ=${flConfig.hyperparams.sigma}` : "No (trusted)",
      compress,
      bw: `${sample.bandwidth_mbps} Mbps`,
      cap: `${Math.round(capFrac * 100)}%`,
      capFrac,
    };
  });

  // ── Optimisation cards with live hyperparam values ────────────────────────
  const { c_clip, sigma, mu, sparsify_topk_ratio } = flConfig.hyperparams;
  const topkPct = Math.round(sparsify_topk_ratio * 100);
  const batchLine = uniqueTiers
    .map((t) => {
      const s = flConfig.clients.find((c) => c.tier === t);
      return `${t}→${s?.batch_size ?? "?"}`;
    })
    .join(", ");

  const optimisations = [
    {
      icon: Lock,
      title: "DP-SGD",
      desc: `L2 gradient clipping (C=${c_clip}) + Gaussian noise (σ=${sigma}) on every backward pass. Tier S is exempt (trusted hospital server).`,
    },
    {
      icon: Zap,
      title: "INT8 Quantisation",
      desc: "Tier C/D apply torch.quantize_dynamic to Linear layers before weight upload, cutting payload by ~75%.",
    },
    {
      icon: Layers,
      title: "Top-K Sparsification",
      desc: `Tier D computes weight deltas and keeps only the top ${topkPct}% by magnitude. Remaining ${100 - topkPct}% are zeroed before upload.`,
    },
    {
      icon: Brain,
      title: "FedProx Penalty",
      desc: `Each client minimises loss + (μ/2)‖w−w_global‖². Prevents client drift in Non-IID settings. μ=${mu}.`,
    },
    {
      icon: Cpu,
      title: "Selective Layer Freezing",
      desc: "Tier B/C/D freeze the CNN stem (first conv block). Reduces local FLOPS while still adapting task-specific layers.",
    },
    {
      icon: Wifi,
      title: "Adaptive Batching",
      desc: `Batch size scales with tier compute: ${batchLine}. Prevents OOM on constrained devices.`,
    },
  ];

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">System Architecture</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">
          Hierarchical {flConfig.servers.length}-server FL topology · {flConfig.clients.length} clients · {uniqueTiers.length} tiers
        </p>
      </div>

      {/* Topology diagram */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Globe className="h-3.5 w-3.5" /> Network Topology
          </CardTitle>
        </CardHeader>
        <CardContent>
          {/* Global model node */}
          <div className="flex justify-center mb-3">
            <div className="border border-foreground/20 bg-secondary/50 rounded-lg px-6 py-3 text-center">
              <Globe className="h-5 w-5 mx-auto mb-1 text-foreground/60" />
              <p className="font-mono text-xs font-bold">Global Model</p>
              <p className="font-mono text-[10px] text-muted-foreground">Hierarchical Aggregator · {flConfig.model_meta.fl_strategy}</p>
            </div>
          </div>

          <div className="flex justify-center mb-3">
            <div className="flex flex-col items-center gap-0.5">
              <ArrowDown className="h-4 w-4 text-muted-foreground/40" />
              <ArrowDown className="h-4 w-4 text-muted-foreground/40 -mt-2" />
            </div>
          </div>

          {/* Servers */}
          <div className={`grid gap-4 mb-3 grid-cols-${Math.min(servers.length, 2)}`}>
            {servers.map((srv) => (
              <div key={srv.id} className={cn("border rounded-lg p-3", srv.color)}>
                <div className="flex items-center gap-2 mb-2">
                  <Database className="h-4 w-4" />
                  <span className="font-mono text-sm font-bold">{srv.name}</span>
                  <Badge variant="outline" className="text-[9px] px-1.5 ml-auto capitalize">{srv.role}</Badge>
                </div>
                <p className="font-mono text-[10px] text-muted-foreground mb-2">{srv.desc}</p>
                <div className="space-y-0.5">
                  {srv.clientLabels.map((c) => (
                    <div key={c} className="font-mono text-[10px] text-foreground/70 flex items-center gap-1">
                      <span className="w-1 h-1 rounded-full bg-current inline-block" />
                      {c}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="flex justify-center mb-3">
            <ArrowDown className="h-4 w-4 text-muted-foreground/40" />
          </div>

          {/* Client tier grid */}
          <div className={`grid grid-cols-2 sm:grid-cols-${Math.min(uniqueTiers.length, 5)} gap-2`}>
            {tierRows.map((t) => (
              <div key={t.tier} className={cn("border rounded p-2 text-center", t.ui.bgClass, t.ui.color)}>
                <p className="font-mono text-lg font-bold">T{t.tier}</p>
                <p className="font-mono text-[9px] leading-tight opacity-70">{t.label}</p>
              </div>
            ))}
          </div>

          {/* Failover note — only relevant with 2+ servers */}
          {servers.length >= 2 && (
            <div className="mt-4 p-3 bg-destructive/5 border border-destructive/20 rounded flex items-start gap-2">
              <ArrowRight className="h-3.5 w-3.5 text-destructive shrink-0 mt-0.5" />
              <p className="font-mono text-[11px] text-muted-foreground">
                <span className="text-destructive font-semibold">Failover:</span> if{" "}
                {servers.find((s) => s.role === "primary")?.name ?? "Server-0"} goes down,{" "}
                {servers.find((s) => s.role === "secondary")?.name ?? "Server-1"} promotes to primary.
                Global aggregation continues in degraded mode until the primary recovers.
              </p>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Tier comparison table */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Server className="h-3.5 w-3.5" /> Heterogeneous Client Capabilities
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="overflow-x-auto">
            <table className="w-full text-[11px] font-mono">
              <thead>
                <tr className="text-muted-foreground border-b border-border">
                  {["Tier", "Label", "Model", "Batch", "Epochs", "DP", "Compression", "Bandwidth", "Capability"].map((h) => (
                    <th key={h} className="text-left pb-2 pr-4 font-medium">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tierRows.map((t) => (
                  <tr key={t.tier} className="border-b border-border/50 hover:bg-secondary/30 transition-colors">
                    <td className="py-2 pr-4">
                      <Badge variant="outline" className={cn("text-[9px]", t.ui.badge)}>{t.tier}</Badge>
                    </td>
                    <td className="py-2 pr-4 text-foreground">{t.label}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.model}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.batch}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.epochs}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.dp}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.compress}</td>
                    <td className="py-2 pr-4 text-foreground/70">{t.bw}</td>
                    <td className="py-2 pr-4">
                      <div className="flex items-center gap-1.5">
                        <div className="h-1.5 w-16 bg-secondary rounded-full overflow-hidden">
                          <div className="h-full bg-primary rounded-full" style={{ width: t.cap }} />
                        </div>
                        <span className="text-foreground/70">{t.cap}</span>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* Optimisation cards */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Zap className="h-3.5 w-3.5" /> Implemented Optimisations
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {optimisations.map(({ icon: Icon, title, desc }) => (
              <div key={title} className="border border-border rounded-lg p-3 bg-secondary/20 hover:border-primary/30 transition-colors">
                <div className="flex items-center gap-2 mb-2">
                  <Icon className="h-3.5 w-3.5 text-primary" />
                  <span className="font-mono text-xs font-semibold">{title}</span>
                </div>
                <p className="text-[10px] font-mono text-muted-foreground leading-relaxed">{desc}</p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
