import { AlertTriangle, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function ErrorState({ className, title = "Data Error", message = "Failed to load data.", onRetry }: { className?: string; title?: string; message?: string; onRetry?: () => void }) {
  return (
    <div className={cn("flex flex-col items-center justify-center p-8 text-center animate-in fade-in duration-500 bg-destructive/10 rounded-lg border border-destructive/20", className)}>
      <AlertTriangle className="h-10 w-10 text-destructive mb-4" />
      <h3 className="text-lg font-semibold text-destructive mb-1">{title}</h3>
      <p className="text-sm text-destructive/80 mb-4 max-w-md">{message}</p>
      {onRetry && (
        <Button variant="outline" size="sm" onClick={onRetry} className="border-destructive/30 hover:bg-destructive/20 text-destructive hover:text-destructive">
          <RefreshCw className="mr-2 h-4 w-4" />
          Retry
        </Button>
      )}
    </div>
  );
}
