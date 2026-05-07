import { useListClients } from "@workspace/api-client-react";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatNumber, formatBytes } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Server, Cpu, HardDrive, CheckCircle2, XCircle, Loader2 } from "lucide-react";

export default function Clients() {
  const { data: clients, isLoading, isError, refetch } = useListClients();

  if (isLoading) return <LoadingState text="Scanning network for clients..." />;
  if (isError || !clients) return <ErrorState onRetry={() => refetch()} />;

  const getStatusBadge = (status: string) => {
    switch (status) {
      case "connected": return <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20"><CheckCircle2 className="w-3 h-3 mr-1" /> Connected</Badge>;
      case "training": return <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20"><Loader2 className="w-3 h-3 mr-1 animate-spin" /> Training</Badge>;
      case "disconnected": return <Badge variant="outline" className="bg-destructive/10 text-destructive border-destructive/20"><XCircle className="w-3 h-3 mr-1" /> Offline</Badge>;
      case "idle": return <Badge variant="outline" className="bg-muted text-muted-foreground border-muted-foreground/20">Idle</Badge>;
      default: return <Badge variant="outline">{status}</Badge>;
    }
  };

  const getTierBadge = (tier: string) => {
    switch (tier) {
      case "A": return <Badge className="bg-chart-1 text-chart-1-foreground hover:bg-chart-1/80">Tier A</Badge>;
      case "B": return <Badge className="bg-chart-2 text-chart-2-foreground hover:bg-chart-2/80">Tier B</Badge>;
      case "C": return <Badge className="bg-chart-5 text-chart-5-foreground hover:bg-chart-5/80">Tier C</Badge>;
      default: return <Badge>{tier}</Badge>;
    }
  };

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Participating Hospitals</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">Distributed compute nodes contributing to the global model.</p>
      </div>

      <Card className="border-card-border overflow-hidden">
        <CardHeader className="bg-secondary/50 border-b border-border">
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Server className="h-4 w-4" /> Node Topology
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <Table>
            <TableHeader className="bg-background/50">
              <TableRow className="border-border hover:bg-transparent">
                <TableHead className="font-mono text-xs uppercase">Node ID</TableHead>
                <TableHead className="font-mono text-xs uppercase">Status</TableHead>
                <TableHead className="font-mono text-xs uppercase">Tier</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Samples</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Compute</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Memory</TableHead>
                <TableHead className="font-mono text-xs uppercase text-center">Compression</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Last Sync</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {clients.map((client) => (
                <TableRow key={client.id} className="border-border hover:bg-secondary/30 transition-colors group">
                  <TableCell className="font-mono font-medium text-foreground">
                    <div className="flex items-center gap-2">
                      <div className="h-8 w-8 rounded bg-primary/10 flex items-center justify-center border border-primary/20 text-primary">
                        <Server className="h-4 w-4" />
                      </div>
                      {client.clientId}
                    </div>
                  </TableCell>
                  <TableCell>{getStatusBadge(client.status)}</TableCell>
                  <TableCell>{getTierBadge(client.tier)}</TableCell>
                  <TableCell className="text-right font-mono">{formatNumber(client.nSamples, 0)}</TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    <span className="flex items-center justify-end gap-1">
                      {client.cpuLimit} cores <Cpu className="h-3 w-3 opacity-50" />
                    </span>
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    <span className="flex items-center justify-end gap-1">
                      {formatBytes(client.ramLimitMb * 1024 * 1024, 0)} <HardDrive className="h-3 w-3 opacity-50" />
                    </span>
                  </TableCell>
                  <TableCell className="text-center">
                    {client.compressionEnabled ? (
                      <Badge variant="outline" className="bg-primary/5 text-primary border-primary/20 text-[10px]">Active</Badge>
                    ) : (
                      <span className="text-muted-foreground/50 text-xs font-mono">-</span>
                    )}
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    {client.lastRound ? `Round ${client.lastRound}` : '-'}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
