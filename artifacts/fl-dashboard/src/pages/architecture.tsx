import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import {
  Database, Server, Globe, ArrowDown, ArrowRight,
  Layers, Zap, Lock, Cpu, Wifi, Brain,
} from "lucide-react";

// ─────────────────────────────────────────────────────────────────────────────
// Static topology data
// ─────────────────────────────────────────────────────────────────────────────

const SERVERS = [
  {
    id: 0, name: "Server-0", role: "Primary",
    color: "border-primary/40 bg-primary/5 text-primary",
    clients: ["client_7 (T-S)", "client_1 (T-A)", "client_2 (T-A)", "client_3 (T-B)"],
    desc: "High-bandwidth clients · Full CNN · Weighted FedAvg",
  },
  {
    id: 1, name: "Server-1", role: "Secondary",
    color: "border-accuracy/40 bg-accuracy/5 text-accuracy",
    clients: ["client_4 (T-B)", "client_5 (T-C)", "client_6 (T-C)", "client_8 (T-D)"],
    desc: "Edge/constrained clients · INT8 + Sparse · Fault-tolerant",
  },
];

const TIERS = [
  {
    tier: "S", color: "bg-purple-400/10 border-purple-400/30 text-purple-400",
    label: "GPU Server", model: "Full MedicalCNN",
    batch: 32, epochs: 5, dp: "No (trusted)", compress: "None",
    bw: "1000 Mbps", cap: "100%",
  },
  {
    tier: "A", color: "bg-chart-1/10 border-chart-1/30 text-chart-1",
    label: "GPU Workstation", model: "Full MedicalCNN",
    batch: 16, epochs: 3, dp: "DP-SGD σ=0.5", compress: "None",
    bw: "100 Mbps", cap: "80%",
  },
  {
    tier: "B", color: "bg-chart-2/10 border-chart-2/30 text-chart-2",
    label: "CPU Workstation", model: "Full MedicalCNN (stem frozen)",
    batch: 8, epochs: 2, dp: "DP-SGD σ=0.5", compress: "None",
    bw: "50 Mbps", cap: "60%",
  },
  {
    tier: "C", color: "bg-chart-5/10 border-chart-5/30 text-chart-5",
    label: "Edge Device (INT8)", model: "Full MedicalCNN → INT8",
    batch: 4, epochs: 1, dp: "DP-SGD σ=0.5", compress: "INT8 (×4 less)",
    bw: "10 Mbps", cap: "35%",
  },
  {
    tier: "D", color: "bg-orange-400/10 border-orange-400/30 text-orange-400",
    label: "Ultra-Edge / IoT", model: "LightweightCNN → INT8 + Top-10% sparse",
    batch: 2, epochs: 1, dp: "DP-SGD σ=0.5", compress: "INT8 + Sparsify",
    bw: "1.5 Mbps", cap: "10%",
  },
];

const OPTIMISATIONS = [
  { icon: Lock,   title: "DP-SGD",                desc: "L2 gradient clipping (C=1.0) + Gaussian noise (σ=0.5) on every backward pass. Tier S is exempt (trusted hospital server)." },
  { icon: Zap,    title: "INT8 Quantisation",      desc: "Tier C/D apply torch.quantize_dynamic to Linear layers before weight upload, cutting payload by ~75%." },
  { icon: Layers, title: "Top-K Sparsification",   desc: "Tier D computes weight deltas and keeps only the top 10% by magnitude. Remaining 90% are zeroed before upload." },
  { icon: Brain,  title: "FedProx Penalty",         desc: "Each client minimises loss + (μ/2)‖w−w_global‖². Prevents client drift in Non-IID settings. μ=0.01." },
  { icon: Cpu,    title: "Selective Layer Freezing",desc: "Tier B/C/D freeze the CNN stem (first conv block). Reduces local FLOPS while still adapting task-specific layers." },
  { icon: Wifi,   title: "Adaptive Batching",       desc: "Batch size scales with tier compute: S→32, A→16, B→8, C→4, D→2. Prevents OOM on constrained devices." },
];

// ─────────────────────────────────────────────────────────────────────────────
// Components
// ─────────────────────────────────────────────────────────────────────────────

function NodeBox({ label, color, children }: { label: string; color: string; children: React.ReactNode }) {
  return (
    <div className={cn("border rounded-lg p-3 text-center", color)}>
      <p className="font-mono text-[10px] uppercase tracking-wider mb-1 opacity-70">{label}</p>
      {children}
    </div>
  );
}

export default function Architecture() {
  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">System Architecture</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">
          Hierarchical dual-server FL topology · 8 clients · 5 tiers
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
          {/* Global model */}
          <div className="flex justify-center mb-3">
            <div className="border border-foreground/20 bg-secondary/50 rounded-lg px-6 py-3 text-center">
              <Globe className="h-5 w-5 mx-auto mb-1 text-foreground/60" />
              <p className="font-mono text-xs font-bold">Global Model</p>
              <p className="font-mono text-[10px] text-muted-foreground">Hierarchical Aggregator</p>
            </div>
          </div>

          {/* Arrow down */}
          <div className="flex justify-center mb-3">
            <div className="flex flex-col items-center gap-0.5">
              <ArrowDown className="h-4 w-4 text-muted-foreground/40" />
              <ArrowDown className="h-4 w-4 text-muted-foreground/40 -mt-2" />
            </div>
          </div>

          {/* Two servers */}
          <div className="grid grid-cols-2 gap-4 mb-3">
            {SERVERS.map((srv) => (
              <div key={srv.id} className={cn("border rounded-lg p-3", srv.color)}>
                <div className="flex items-center gap-2 mb-2">
                  <Database className="h-4 w-4" />
                  <span className="font-mono text-sm font-bold">{srv.name}</span>
                  <Badge variant="outline" className="text-[9px] px-1.5 ml-auto">{srv.role}</Badge>
                </div>
                <p className="font-mono text-[10px] text-muted-foreground mb-2">{srv.desc}</p>
                <div className="space-y-0.5">
                  {srv.clients.map((c) => (
                    <div key={c} className="font-mono text-[10px] text-foreground/70 flex items-center gap-1">
                      <span className="w-1 h-1 rounded-full bg-current inline-block" />
                      {c}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {/* Arrow down to clients */}
          <div className="flex justify-center mb-3">
            <ArrowDown className="h-4 w-4 text-muted-foreground/40" />
          </div>

          {/* Client tier grid */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
            {TIERS.map((t) => (
              <div key={t.tier} className={cn("border rounded p-2 text-center", t.color)}>
                <p className="font-mono text-lg font-bold">T{t.tier}</p>
                <p className="font-mono text-[9px] leading-tight">{t.label}</p>
              </div>
            ))}
          </div>

          {/* Failover arrow */}
          <div className="mt-4 p-3 bg-destructive/5 border border-destructive/20 rounded flex items-start gap-2">
            <ArrowRight className="h-3.5 w-3.5 text-destructive shrink-0 mt-0.5" />
            <p className="font-mono text-[11px] text-muted-foreground">
              <span className="text-destructive font-semibold">Failover:</span> if Server-0 goes down, Server-1 promotes to primary.
              Global aggregation continues in degraded mode using only Server-1's model.
              Server-0 recovers after 3 rounds and roles are restored.
            </p>
          </div>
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
                {TIERS.map((t) => (
                  <tr key={t.tier} className="border-b border-border/50 hover:bg-secondary/30 transition-colors">
                    <td className="py-2 pr-4">
                      <Badge variant="outline" className={cn("text-[9px]", t.color)}>{t.tier}</Badge>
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

      {/* Optimisations grid */}
      <Card className="border-card-border">
        <CardHeader>
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Zap className="h-3.5 w-3.5" /> Implemented Optimisations
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {OPTIMISATIONS.map(({ icon: Icon, title, desc }) => (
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
