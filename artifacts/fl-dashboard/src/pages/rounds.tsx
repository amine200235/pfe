import { useListRounds } from "@workspace/api-client-react";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatNumber, formatPercent, formatDate } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Database, Clock, CheckCircle2, XCircle, Loader2, Hourglass } from "lucide-react";

export default function Rounds() {
  const { data: rounds, isLoading, isError, refetch } = useListRounds();

  if (isLoading) return <LoadingState text="Loading training history..." />;
  if (isError || !rounds) return <ErrorState onRetry={() => refetch()} />;

  const sortedRounds = [...rounds].sort((a, b) => b.roundNumber - a.roundNumber);

  const getStatusBadge = (status: string) => {
    switch (status) {
      case "completed": return <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20"><CheckCircle2 className="w-3 h-3 mr-1" /> Success</Badge>;
      case "in_progress": return <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20"><Loader2 className="w-3 h-3 mr-1 animate-spin" /> Training</Badge>;
      case "failed": return <Badge variant="outline" className="bg-destructive/10 text-destructive border-destructive/20"><XCircle className="w-3 h-3 mr-1" /> Failed</Badge>;
      case "pending": return <Badge variant="outline" className="bg-muted text-muted-foreground border-muted-foreground/20"><Hourglass className="w-3 h-3 mr-1" /> Pending</Badge>;
      default: return <Badge variant="outline">{status}</Badge>;
    }
  };

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Training Ledger</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">Immutable history of federated aggregation rounds.</p>
      </div>

      <Card className="border-card-border overflow-hidden">
        <CardHeader className="bg-secondary/50 border-b border-border">
          <CardTitle className="font-mono text-sm text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Database className="h-4 w-4" /> Aggregation Log
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <Table>
            <TableHeader className="bg-background/50">
              <TableRow className="border-border hover:bg-transparent">
                <TableHead className="font-mono text-xs uppercase w-24">Round</TableHead>
                <TableHead className="font-mono text-xs uppercase">Status</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Global Accuracy</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Global Loss</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Nodes</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">DP Cost (ε)</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Duration</TableHead>
                <TableHead className="font-mono text-xs uppercase text-right">Completed</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sortedRounds.map((round) => (
                <TableRow key={round.id} className="border-border hover:bg-secondary/30 transition-colors group">
                  <TableCell className="font-mono font-bold text-primary">#{round.roundNumber}</TableCell>
                  <TableCell>{getStatusBadge(round.status)}</TableCell>
                  <TableCell className="text-right font-mono font-medium text-foreground">
                    {round.globalAccuracy > 0 ? formatPercent(round.globalAccuracy) : '-'}
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    {round.globalLoss > 0 ? formatNumber(round.globalLoss, 4) : '-'}
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    {round.activeClients} <span className="text-[10px] opacity-50">/ {round.totalClients}</span>
                  </TableCell>
                  <TableCell className="text-right font-mono text-privacy">
                    {formatNumber(round.epsilonSpent, 3)}
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground">
                    <span className="flex items-center justify-end gap-1">
                      {round.durationSeconds ? `${round.durationSeconds}s` : '-'} <Clock className="h-3 w-3 opacity-50" />
                    </span>
                  </TableCell>
                  <TableCell className="text-right font-mono text-muted-foreground text-xs">
                    {formatDate(round.completedAt)}
                  </TableCell>
                </TableRow>
              ))}
              {sortedRounds.length === 0 && (
                <TableRow>
                  <TableCell colSpan={8} className="h-24 text-center text-muted-foreground font-mono">
                    No rounds recorded yet.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
