import { useState } from "react";
import { useListClients } from "@workspace/api-client-react";
import { LoadingState } from "@/components/loading-state";
import { ErrorState } from "@/components/error-state";
import { formatNumber, formatBytes } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { 
  Server, Cpu, HardDrive, CheckCircle2, XCircle, Loader2, 
  Plus, Pencil, Trash2, Shield, Wifi, Zap
} from "lucide-react";
import { getTierUi } from "@/hooks/use-fl-config";
import { Button } from "@/components/ui/button";
import { 
  Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter, DialogTrigger 
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "@/hooks/use-toast";

export default function Clients() {
  const queryClient = useQueryClient();
  const { data: clients, isLoading, isError, refetch } = useListClients();
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [editingClient, setEditingClient] = useState<any>(null);

  // Form State
  const [formData, setFormData] = useState<any>({
    id: "",
    clientId: "",
    tier: "A",
    serverId: 0,
    cpuLimit: 1.0,
    ramLimitMb: 1024,
    batchSize: 16,
    localEpochs: 3,
    modelVariant: "full",
    compression: "none",
    bandwidthMbps: 100.0,
    dropoutProb: 0.0,
    freezeStem: false
  });

  const upsertMutation = useMutation({
    mutationFn: async (data: any) => {
      const method = editingClient ? "PUT" : "POST";
      const url = editingClient ? `/api/clients/${editingClient.id}` : "/api/clients";
      const res = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["/api/clients"] });
      setIsDialogOpen(false);
      setEditingClient(null);
      toast({ title: editingClient ? "Client Updated" : "Client Registered", description: "Successfully updated network topology." });
    },
    onError: (err: any) => {
      toast({ title: "Operation Failed", description: err.message, variant: "destructive" });
    }
  });

  const deleteMutation = useMutation({
    mutationFn: async (id: string) => {
      const res = await fetch(`/api/clients/${id}`, { method: "DELETE" });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["/api/clients"] });
      toast({ title: "Client Removed", description: "Hospital has been disconnected from the network." });
    }
  });

  if (isLoading) return <LoadingState text="Scanning network for clients..." />;
  if (isError || !clients) return <ErrorState onRetry={() => refetch()} />;

  const handleOpenDialog = (client: any = null) => {
    if (client) {
      setEditingClient(client);
      setFormData({ ...client });
    } else {
      setEditingClient(null);
      setFormData({
        id: `client_${Date.now()}`,
        clientId: "",
        tier: "B",
        serverId: 0,
        cpuLimit: 1.0,
        ramLimitMb: 1024,
        batchSize: 16,
        localEpochs: 3,
        modelVariant: "full",
        compression: "none",
        bandwidthMbps: 50.0,
        dropoutProb: 0.05,
        freezeStem: true
      });
    }
    setIsDialogOpen(true);
  };

  const getStatusBadge = (status: string) => {
    switch (status) {
      case "connected":
        return <Badge variant="outline" className="bg-primary/10 text-primary border-primary/20"><CheckCircle2 className="w-3 h-3 mr-1" /> Connected</Badge>;
      case "training":
        return <Badge variant="outline" className="bg-accuracy/10 text-accuracy border-accuracy/20"><Loader2 className="w-3 h-3 mr-1 animate-spin" /> Training</Badge>;
      case "disconnected":
      case "dropout":
        return <Badge variant="outline" className="bg-destructive/10 text-destructive border-destructive/20"><XCircle className="w-3 h-3 mr-1" /> Offline</Badge>;
      case "idle":
        return <Badge variant="outline" className="bg-muted text-muted-foreground border-muted-foreground/20">Idle</Badge>;
      default:
        return <Badge variant="outline">{status}</Badge>;
    }
  };

  const getTierBadge = (tier: string) => {
    const ui = getTierUi(tier);
    return (
      <Badge variant="outline" className={ui.badge}>
        Tier {tier}
      </Badge>
    );
  };

  const uniqueTiers = [...new Set(clients.map((c) => c.tier))].sort();

  return (
    <div className="space-y-6 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      <div className="flex items-start justify-between">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Participating Hospitals</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            {clients.length} compute nodes · CRUD operations enabled.
          </p>
        </div>
        <div className="flex gap-3">
          <Dialog open={isDialogOpen} onOpenChange={setIsDialogOpen}>
            <Button onClick={() => handleOpenDialog()} className="gap-2 bg-primary hover:bg-primary/90 text-primary-foreground shadow-lg shadow-primary/20">
              <Plus className="h-4 w-4" /> Register Hospital
            </Button>
            <DialogContent className="sm:max-w-[600px] bg-background border-border shadow-2xl">
              <DialogHeader>
                <DialogTitle className="flex items-center gap-2 text-xl">
                  <Shield className="h-5 w-5 text-primary" />
                  {editingClient ? "Update Hospital Config" : "Register New FL Node"}
                </DialogTitle>
              </DialogHeader>
              
              <div className="grid grid-cols-2 gap-6 py-4">
                <div className="space-y-4">
                  <div className="space-y-2">
                    <Label htmlFor="clientId" className="text-xs font-mono uppercase text-muted-foreground">Human-Readable Name</Label>
                    <Input 
                      id="clientId" 
                      placeholder="e.g. Hospital 9 (West)" 
                      value={formData.clientId}
                      onChange={(e) => setFormData({...formData, clientId: e.target.value})}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">Hardware Tier</Label>
                      <Select value={formData.tier} onValueChange={(v) => setFormData({...formData, tier: v})}>
                        <SelectTrigger><SelectValue /></SelectTrigger>
                        <SelectContent>
                          <SelectItem value="S">Tier S (Server)</SelectItem>
                          <SelectItem value="A">Tier A (Workstation)</SelectItem>
                          <SelectItem value="B">Tier B (PC)</SelectItem>
                          <SelectItem value="C">Tier C (Edge)</SelectItem>
                          <SelectItem value="D">Tier D (IoT)</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">FL Server ID</Label>
                      <Select value={String(formData.serverId)} onValueChange={(v) => setFormData({...formData, serverId: parseInt(v)})}>
                        <SelectTrigger><SelectValue /></SelectTrigger>
                        <SelectContent>
                          <SelectItem value="0">Server 0 (Primary)</SelectItem>
                          <SelectItem value="1">Server 1 (Edge)</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">CPU Cores</Label>
                      <Input type="number" step="0.25" value={formData.cpuLimit} onChange={(e) => setFormData({...formData, cpuLimit: parseFloat(e.target.value)})} />
                    </div>
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">RAM (MB)</Label>
                      <Input type="number" value={formData.ramLimitMb} onChange={(e) => setFormData({...formData, ramLimitMb: parseInt(e.target.value)})} />
                    </div>
                  </div>
                </div>

                <div className="space-y-4">
                  <div className="grid grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">Batch Size</Label>
                      <Input type="number" value={formData.batchSize} onChange={(e) => setFormData({...formData, batchSize: parseInt(e.target.value)})} />
                    </div>
                    <div className="space-y-2">
                      <Label className="text-xs font-mono uppercase text-muted-foreground">Local Epochs</Label>
                      <Input type="number" value={formData.localEpochs} onChange={(e) => setFormData({...formData, localEpochs: parseInt(e.target.value)})} />
                    </div>
                  </div>
                  <div className="space-y-2">
                    <Label className="text-xs font-mono uppercase text-muted-foreground">Model Variant</Label>
                    <Select value={formData.modelVariant} onValueChange={(v) => setFormData({...formData, modelVariant: v})}>
                      <SelectTrigger><SelectValue /></SelectTrigger>
                      <SelectContent>
                        <SelectItem value="full">Full MedicalCNN</SelectItem>
                        <SelectItem value="lightweight">LightweightCNN</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label className="text-xs font-mono uppercase text-muted-foreground">Bandwidth (Mbps)</Label>
                    <Input type="number" value={formData.bandwidthMbps} onChange={(e) => setFormData({...formData, bandwidthMbps: parseFloat(e.target.value)})} />
                  </div>
                  <div className="flex items-center justify-between p-3 bg-secondary/30 rounded-lg border border-border">
                    <div className="space-y-0.5">
                      <Label className="text-sm font-medium">Freeze Stem</Label>
                      <p className="text-xs text-muted-foreground">Selective layer freezing</p>
                    </div>
                    <Switch 
                      checked={formData.freezeStem} 
                      onCheckedChange={(v) => setFormData({...formData, freezeStem: v})} 
                    />
                  </div>
                </div>
              </div>

              <DialogFooter className="bg-secondary/10 -mx-6 -mb-6 p-6 border-t border-border mt-2">
                <Button variant="outline" onClick={() => setIsDialogOpen(false)}>Cancel</Button>
                <Button 
                  onClick={() => upsertMutation.mutate(formData)}
                  disabled={upsertMutation.isPending}
                  className="bg-primary text-primary-foreground min-w-[120px]"
                >
                  {upsertMutation.isPending ? <Loader2 className="animate-spin" /> : editingClient ? "Save Changes" : "Register Hospital"}
                </Button>
              </DialogFooter>
            </DialogContent>
          </Dialog>
        </div>
      </div>

      <Card className="border-card-border overflow-hidden bg-background/50 backdrop-blur-sm shadow-xl">
        <CardHeader className="bg-secondary/30 border-b border-border py-4">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-widest flex items-center gap-2">
            <Server className="h-3 w-3" /> Live Topology Controller
          </CardTitle>
        </CardHeader>
        <CardContent className="p-0">
          <Table>
            <TableHeader className="bg-secondary/10">
              <TableRow className="border-border hover:bg-transparent">
                <TableHead className="font-mono text-[10px] uppercase">Hospital Identity</TableHead>
                <TableHead className="font-mono text-[10px] uppercase">Status</TableHead>
                <TableHead className="font-mono text-[10px] uppercase">Tier</TableHead>
                <TableHead className="font-mono text-[10px] uppercase text-right">Resources</TableHead>
                <TableHead className="font-mono text-[10px] uppercase text-right">Network</TableHead>
                <TableHead className="font-mono text-[10px] uppercase text-right">Actions</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {clients.map((client) => {
                const ui = getTierUi(client.tier);
                return (
                  <TableRow key={client.id} className="border-border hover:bg-secondary/30 transition-all group">
                    <TableCell className="py-4">
                      <div className="flex items-center gap-3">
                        <div className={`h-10 w-10 rounded-xl flex items-center justify-center border-2 shadow-inner ${ui.bgClass}`}>
                          <Server className={`h-5 w-5 ${ui.color}`} />
                        </div>
                        <div>
                          <div className="font-bold text-foreground">{client.clientId}</div>
                          <div className="text-[10px] font-mono text-muted-foreground uppercase opacity-70">{client.id}</div>
                        </div>
                      </div>
                    </TableCell>
                    <TableCell>{getStatusBadge(client.status)}</TableCell>
                    <TableCell>{getTierBadge(client.tier)}</TableCell>
                    <TableCell className="text-right">
                      <div className="space-y-1">
                        <div className="text-xs font-mono flex items-center justify-end gap-1.5">
                          {client.cpuLimit} cores <Cpu className="h-3 w-3 text-muted-foreground" />
                        </div>
                        <div className="text-[10px] font-mono text-muted-foreground flex items-center justify-end gap-1.5">
                          {formatBytes(client.ramLimitMb * 1024 * 1024, 0)} <HardDrive className="h-2.5 w-2.5" />
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="space-y-1">
                        <div className="text-xs font-mono flex items-center justify-end gap-1.5">
                          {client.bandwidthMbps} Mbps <Wifi className="h-3 w-3 text-muted-foreground" />
                        </div>
                        <div className="text-[10px] font-mono text-muted-foreground flex items-center justify-end gap-1.5">
                          {client.dropoutProb > 0 ? `${(client.dropoutProb * 100).toFixed(0)}% drop` : "Reliable"} <Zap className="h-2.5 w-2.5" />
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="text-right">
                      <div className="flex justify-end gap-2">
                        <Button 
                          variant="ghost" 
                          size="icon" 
                          className="h-8 w-8 hover:bg-primary/20 hover:text-primary transition-colors"
                          onClick={() => handleOpenDialog(client)}
                        >
                          <Pencil className="h-4 w-4" />
                        </Button>
                        <Button 
                          variant="ghost" 
                          size="icon" 
                          className="h-8 w-8 hover:bg-destructive/20 hover:text-destructive transition-colors"
                          onClick={() => {
                            if (confirm(`Remove ${client.clientId} from the network?`)) {
                              deleteMutation.mutate(client.id);
                            }
                          }}
                        >
                          <Trash2 className="h-4 w-4" />
                        </Button>
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </CardContent>
      </Card>
    </div>
  );
}
