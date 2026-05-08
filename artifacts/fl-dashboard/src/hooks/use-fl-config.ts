import { useQuery } from "@tanstack/react-query";

export interface FlClientConfig {
  id: string;
  tier: string;
  server_id: number;
  cpu_limit: number;
  ram_limit_mb: number;
  batch_size: number;
  local_epochs: number;
  model_variant: string;
  compression: string;
  bandwidth_mbps: number;
  dropout_prob: number;
  freeze_stem: boolean;
  capability: number;
}

export interface FlServerConfig {
  id: number;
  name: string;
  role: string;
  client_ids: string[];
}

export interface FlModelMeta {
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

export interface FlConfig {
  total_rounds: number;
  privacy_budget_limit: number;
  clients: FlClientConfig[];
  servers: FlServerConfig[];
  tier_capabilities: Record<string, number>;
  hyperparams: {
    c_clip: number;
    sigma: number;
    mu: number;
    delta: number;
    tier_lr: Record<string, number>;
    sparsify_topk_ratio: number;
    dirichlet_alpha: number;
  };
  model_meta: FlModelMeta;
}

export function useFlConfig() {
  return useQuery<FlConfig>({
    queryKey: ["fl-config"],
    queryFn: () =>
      fetch("/fl/config").then((r) => {
        if (!r.ok) throw new Error("FL config unavailable");
        return r.json();
      }),
    staleTime: 60_000,
    refetchOnWindowFocus: false,
    retry: 2,
  });
}

// Tier UI metadata lives in the frontend — pure presentation
export const TIER_UI: Record<string, { color: string; badge: string; label: string; bgClass: string }> = {
  S: {
    color: "text-purple-400",
    badge: "bg-purple-400/10 text-purple-400 border-purple-400/20",
    label: "GPU Server",
    bgClass: "bg-purple-400/10 border-purple-400/30",
  },
  A: {
    color: "text-chart-1",
    badge: "bg-chart-1/10 text-chart-1 border-chart-1/20",
    label: "GPU Workstation",
    bgClass: "bg-chart-1/10 border-chart-1/30",
  },
  B: {
    color: "text-chart-2",
    badge: "bg-chart-2/10 text-chart-2 border-chart-2/20",
    label: "CPU Workstation",
    bgClass: "bg-chart-2/10 border-chart-2/30",
  },
  C: {
    color: "text-chart-5",
    badge: "bg-chart-5/10 text-chart-5 border-chart-5/20",
    label: "Edge INT8",
    bgClass: "bg-chart-5/10 border-chart-5/30",
  },
  D: {
    color: "text-orange-400",
    badge: "bg-orange-400/10 text-orange-400 border-orange-400/20",
    label: "Ultra-Edge",
    bgClass: "bg-orange-400/10 border-orange-400/30",
  },
};

export const TIER_HEX: Record<string, string> = {
  S: "#a78bfa",
  A: "hsl(var(--chart-1))",
  B: "hsl(var(--chart-2))",
  C: "hsl(var(--chart-5))",
  D: "#fb923c",
};

export function getTierUi(tier: string) {
  return (
    TIER_UI[tier] ?? {
      color: "text-muted-foreground",
      badge: "bg-muted text-muted-foreground border-border",
      label: tier,
      bgClass: "bg-muted/10 border-border",
    }
  );
}

export function getTierHex(tier: string) {
  return TIER_HEX[tier] ?? "#888";
}

/** Build a human-readable spec string from a client config. */
export function buildClientSpecs(c: FlClientConfig): string {
  const ram =
    c.ram_limit_mb >= 1024
      ? `${c.ram_limit_mb / 1024}G`
      : `${c.ram_limit_mb}M`;
  const parts = [
    `${c.cpu_limit} CPU`,
    `${ram}`,
    `batch ${c.batch_size}`,
    `${c.local_epochs}ep`,
  ];
  if (c.freeze_stem) parts.push("stem frozen");
  if (c.compression !== "none") parts.push(c.compression.toUpperCase());
  if (c.bandwidth_mbps < 10) parts.push(`${c.bandwidth_mbps} Mbps`);
  if (c.dropout_prob > 0) parts.push(`${(c.dropout_prob * 100).toFixed(0)}% drop`);
  return parts.join(" · ");
}
