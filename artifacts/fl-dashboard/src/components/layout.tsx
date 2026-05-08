import { Link, useLocation } from "wouter";
import { cn } from "@/lib/utils";
import { useQuery } from "@tanstack/react-query";
import { useFlConfig } from "@/hooks/use-fl-config";
import { Activity, Users, Shield, Radio, Database, ChevronRight, Stethoscope, FlaskConical, Network, Microscope, BarChart3 } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: Activity },
  { href: "/clients", label: "Clients", icon: Users },
  { href: "/rounds", label: "Training Rounds", icon: Database },
  { href: "/privacy", label: "Privacy Budget", icon: Shield },
  { href: "/communication", label: "Communication", icon: Radio },
];

const SIM_ITEMS = [
  { href: "/simulation",   label: "Live Simulation", icon: FlaskConical },
  { href: "/architecture", label: "Architecture",    icon: Network },
  { href: "/inference",    label: "Image Inference", icon: Microscope },
  { href: "/analytics",    label: "FL Analytics",    icon: BarChart3 },
];

function useFlHealth() {
  return useQuery<{ status: string }>({
    queryKey: ["fl-health"],
    queryFn: () =>
      fetch("/fl/healthz")
        .then((r) => (r.ok ? r.json() : Promise.reject()))
        .catch(() => ({ status: "offline" })),
    refetchInterval: 10_000,
    staleTime: 0,
  });
}

export function Layout({ children }: { children: React.ReactNode }) {
  const [location] = useLocation();
  const { data: health } = useFlHealth();
  const { data: flConfig } = useFlConfig();

  const isLive = health?.status === "ok";
  const primaryServer = flConfig?.servers.find((s) => s.role === "primary");
  const aggregatorLabel = primaryServer?.name ?? "Node-0";

  return (
    <div className="flex min-h-screen bg-background text-foreground dark">
      {/* Sidebar */}
      <aside className="w-64 border-r border-border bg-sidebar flex flex-col hidden md:flex sticky top-0 h-screen overflow-y-auto">
        <div className="p-6 border-b border-border flex items-center gap-3">
          <div className="bg-primary/20 p-2 rounded-md">
            <Stethoscope className="h-6 w-6 text-primary" />
          </div>
          <div>
            <h1 className="font-bold text-sm tracking-wide text-foreground">FL MEDIC-NET</h1>
            <p className="text-[10px] text-muted-foreground font-mono uppercase tracking-widest">Pneumonia-v2.1</p>
          </div>
        </div>
        <nav className="flex-1 py-6 px-3 space-y-1">
          <div className="text-xs font-mono text-muted-foreground/70 mb-4 px-3 uppercase tracking-wider">Monitors</div>
          {NAV_ITEMS.map((item) => {
            const isActive = location === item.href;
            const Icon = item.icon;
            return (
              <Link key={item.href} href={item.href}>
                <div
                  className={cn(
                    "flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-all group cursor-pointer",
                    isActive
                      ? "bg-primary/10 text-primary border border-primary/20 shadow-[0_0_15px_rgba(var(--primary),0.1)]"
                      : "text-muted-foreground hover:bg-secondary hover:text-foreground border border-transparent"
                  )}
                >
                  <Icon className={cn("h-4 w-4", isActive ? "text-primary" : "text-muted-foreground group-hover:text-foreground")} />
                  {item.label}
                  {isActive && <ChevronRight className="h-4 w-4 ml-auto opacity-50" />}
                </div>
              </Link>
            );
          })}
          <div className="text-xs font-mono text-muted-foreground/70 mt-6 mb-3 px-3 uppercase tracking-wider">Python / PyTorch</div>
          {SIM_ITEMS.map((item) => {
            const isActive = location === item.href;
            const Icon = item.icon;
            return (
              <Link key={item.href} href={item.href}>
                <div
                  className={cn(
                    "flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-all group cursor-pointer",
                    isActive
                      ? "bg-chart-2/10 text-chart-2 border border-chart-2/20"
                      : "text-muted-foreground hover:bg-secondary hover:text-foreground border border-transparent"
                  )}
                >
                  <Icon className={cn("h-4 w-4", isActive ? "text-chart-2" : "text-muted-foreground group-hover:text-foreground")} />
                  {item.label}
                  {isActive && <ChevronRight className="h-4 w-4 ml-auto opacity-50" />}
                </div>
              </Link>
            );
          })}
        </nav>
        <div className="p-4 border-t border-border bg-sidebar-accent/50">
          <div className="flex items-center justify-between text-xs font-mono">
            <span className="text-muted-foreground">FL Service</span>
            {isLive ? (
              <span className="flex items-center gap-1.5 text-accuracy">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-accuracy opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-accuracy"></span>
                </span>
                LIVE
              </span>
            ) : (
              <span className="flex items-center gap-1.5 text-muted-foreground">
                <span className="relative inline-flex rounded-full h-2 w-2 bg-muted-foreground/40"></span>
                OFFLINE
              </span>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 flex flex-col min-w-0">
        <header className="h-16 border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60 flex items-center px-6 sticky top-0 z-10">
          <div className="md:hidden flex items-center gap-2 font-bold tracking-wide">
             <Stethoscope className="h-5 w-5 text-primary" />
             FL MEDIC-NET
          </div>
          <div className="ml-auto flex items-center gap-4 text-sm font-mono">
            <div className="hidden sm:flex items-center gap-2 text-muted-foreground bg-secondary px-3 py-1 rounded-full border border-border">
              <span className={cn("w-2 h-2 rounded-full", isLive ? "bg-primary/70" : "bg-muted-foreground/30")}></span>
              Aggregator: {aggregatorLabel}
            </div>
          </div>
        </header>
        <div className="flex-1 p-6 overflow-x-hidden">
          <div className="max-w-6xl mx-auto">
            {children}
          </div>
        </div>
      </main>
    </div>
  );
}
