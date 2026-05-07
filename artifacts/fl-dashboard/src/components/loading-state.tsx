import { Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

export function LoadingState({ className, text = "Loading data..." }: { className?: string; text?: string }) {
  return (
    <div className={cn("flex flex-col items-center justify-center p-8 text-muted-foreground animate-in fade-in duration-500", className)}>
      <Loader2 className="h-8 w-8 animate-spin mb-4 text-primary" />
      <p className="font-mono text-sm tracking-tight">{text}</p>
    </div>
  );
}
