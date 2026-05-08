import { useState, useRef, useCallback, DragEvent, ChangeEvent } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn, formatPercent, formatNumber } from "@/lib/utils";
import {
  Upload, ImageIcon, Brain, Loader2, ShieldAlert, ShieldCheck,
  Clock, BarChart3, Microscope, AlertCircle, RotateCcw, Info,
  Zap, ScanLine,
} from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, Cell, XAxis, YAxis, Tooltip } from "recharts";

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

interface PredictResult {
  label: string;
  confidence: number;
  probabilities: { label: string; prob: number }[];
  latency_ms: number;
  gradcam_b64: string | null;
  model_trained: boolean;
  warning?: string;
}

type DropState = "idle" | "over" | "loading" | "done" | "error";

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

const ACCEPTED = ["image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"];

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// ─────────────────────────────────────────────────────────────────────────────
// Drop-zone component
// ─────────────────────────────────────────────────────────────────────────────

function DropZone({
  onFile,
  state,
}: {
  onFile: (f: File) => void;
  state: DropState;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file && ACCEPTED.includes(file.type)) onFile(file);
    },
    [onFile]
  );

  const handleChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onFile(file);
  };

  const busy = state === "loading";

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      onClick={() => !busy && inputRef.current?.click()}
      className={cn(
        "border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all duration-300 min-h-[200px]",
        isDragging  && "border-primary bg-primary/5 scale-[1.01]",
        !isDragging && state !== "over" && "border-border hover:border-primary/40 hover:bg-secondary/30",
        busy && "pointer-events-none opacity-70",
      )}
    >
      <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={handleChange} />
      {busy ? (
        <>
          <Loader2 className="h-10 w-10 text-primary animate-spin" />
          <p className="font-mono text-sm text-muted-foreground">Running inference...</p>
        </>
      ) : (
        <>
          <div className="p-4 rounded-full bg-secondary/50 border border-border">
            <Upload className="h-8 w-8 text-muted-foreground" />
          </div>
          <div className="text-center">
            <p className="font-semibold text-sm">Drop a chest X-ray image here</p>
            <p className="text-xs text-muted-foreground mt-1 font-mono">JPG · PNG · WebP · BMP — any size</p>
          </div>
          <Button variant="outline" size="sm" className="font-mono text-xs mt-1">
            <ImageIcon className="h-3.5 w-3.5 mr-1.5" />Browse files
          </Button>
        </>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Result card
// ─────────────────────────────────────────────────────────────────────────────

function PredictionCard({ result, imageUrl }: { result: PredictResult; imageUrl: string }) {
  const isPneumonia = result.label === "Pneumonia";
  const [showGradCam, setShowGradCam] = useState(true);

  const probData = result.probabilities.map(({ label, prob }) => ({
    name: label, value: prob,
  }));

  return (
    <div className="space-y-4 animate-in slide-in-from-bottom-4 fade-in duration-500">
      {/* Verdict banner */}
      <div className={cn(
        "rounded-xl border p-4 flex items-center gap-4 transition-all",
        isPneumonia ? "bg-destructive/8 border-destructive/30" : "bg-accuracy/8 border-accuracy/30"
      )}>
        <div className={cn(
          "p-3 rounded-full",
          isPneumonia ? "bg-destructive/10" : "bg-accuracy/10"
        )}>
          {isPneumonia
            ? <ShieldAlert className="h-7 w-7 text-destructive" />
            : <ShieldCheck className="h-7 w-7 text-accuracy" />
          }
        </div>
        <div className="flex-1 min-w-0">
          <p className={cn("text-xl font-bold", isPneumonia ? "text-destructive" : "text-accuracy")}>
            {result.label}
          </p>
          <p className="text-sm text-muted-foreground font-mono">
            Confidence: <span className="font-bold text-foreground">{formatPercent(result.confidence)}</span>
          </p>
        </div>
        <div className="text-right">
          <div className="flex items-center gap-1.5 justify-end text-xs font-mono text-muted-foreground">
            <Clock className="h-3 w-3" />{result.latency_ms.toFixed(1)}ms
          </div>
          <Badge variant="outline" className={cn("mt-1 text-[10px]",
            result.model_trained ? "bg-accuracy/10 text-accuracy border-accuracy/20" : "bg-loss/10 text-loss border-loss/20"
          )}>
            {result.model_trained ? "Trained model" : "Untrained (initialised)"}
          </Badge>
        </div>
      </div>

      {result.warning && (
        <div className="flex items-start gap-2 p-3 rounded border border-loss/20 bg-loss/5 text-xs font-mono text-loss">
          <Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />{result.warning}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Image + Grad-CAM */}
        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <ScanLine className="h-3.5 w-3.5" /> Image Analysis
              </CardTitle>
              {result.gradcam_b64 && (
                <button
                  onClick={() => setShowGradCam((v) => !v)}
                  className="text-[10px] font-mono text-muted-foreground hover:text-foreground transition-colors px-2 py-0.5 rounded border border-border hover:border-primary/30"
                >
                  {showGradCam ? "Show original" : "Show Grad-CAM"}
                </button>
              )}
            </div>
          </CardHeader>
          <CardContent>
            <div className="relative rounded overflow-hidden bg-black aspect-square max-h-64 mx-auto">
              <img
                src={showGradCam && result.gradcam_b64
                  ? `data:image/png;base64,${result.gradcam_b64}`
                  : imageUrl}
                alt="Medical scan"
                className="w-full h-full object-contain"
              />
              {showGradCam && result.gradcam_b64 && (
                <div className="absolute bottom-2 left-2">
                  <Badge variant="outline" className="text-[9px] bg-background/80 backdrop-blur">
                    Grad-CAM overlay
                  </Badge>
                </div>
              )}
            </div>
            {result.gradcam_b64 && (
              <p className="text-[10px] font-mono text-muted-foreground mt-2 text-center">
                Warmer regions = stronger influence on prediction
              </p>
            )}
          </CardContent>
        </Card>

        {/* Probability distribution */}
        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <BarChart3 className="h-3.5 w-3.5" /> Probability Distribution
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {/* Bars */}
            {result.probabilities.map(({ label, prob }) => (
              <div key={label} className="space-y-1">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className={label === "Pneumonia" ? "text-destructive" : "text-accuracy"}>{label}</span>
                  <span className="font-bold">{formatPercent(prob)}</span>
                </div>
                <div className="h-3 bg-secondary rounded-full overflow-hidden border border-border">
                  <div
                    className={cn("h-full rounded-full transition-all duration-700",
                      label === "Pneumonia" ? "bg-destructive" : "bg-accuracy"
                    )}
                    style={{ width: `${prob * 100}%` }}
                  />
                </div>
              </div>
            ))}

            {/* Recharts bar */}
            <div className="h-28 mt-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={probData} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
                  <XAxis dataKey="name" fontSize={11} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 1]} fontSize={10} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false}
                    tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                    formatter={(v: number) => [formatPercent(v)]}
                  />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                    {probData.map((entry) => (
                      <Cell key={entry.name}
                        fill={entry.name === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))"}
                        fillOpacity={0.85}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Meta */}
            <div className="border-t border-border pt-3 grid grid-cols-2 gap-2 text-[10px] font-mono">
              <div><span className="text-muted-foreground">Latency</span><br />
                <span className="font-bold text-foreground">{result.latency_ms.toFixed(2)}ms</span></div>
              <div><span className="text-muted-foreground">Model size</span><br />
                <span className="font-bold text-foreground">~12.6K params</span></div>
              <div><span className="text-muted-foreground">Input</span><br />
                <span className="font-bold text-foreground">32×32 grayscale</span></div>
              <div><span className="text-muted-foreground">Explainability</span><br />
                <span className="font-bold text-foreground">Grad-CAM</span></div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page
// ─────────────────────────────────────────────────────────────────────────────

export default function Inference() {
  const [dropState, setDropState]   = useState<DropState>("idle");
  const [result, setResult]         = useState<PredictResult | null>(null);
  const [imageUrl, setImageUrl]     = useState<string | null>(null);
  const [fileName, setFileName]     = useState<string | null>(null);
  const [fileSize, setFileSize]     = useState<number>(0);
  const [error, setError]           = useState<string | null>(null);

  const handleFile = useCallback(async (file: File) => {
    setDropState("loading");
    setResult(null);
    setError(null);
    setFileName(file.name);
    setFileSize(file.size);

    // Preview
    const reader = new FileReader();
    reader.onload = (e) => setImageUrl(e.target?.result as string);
    reader.readAsDataURL(file);

    try {
      const fd = new FormData();
      fd.append("file", file);
      const res  = await fetch("/fl/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? data.error ?? "Inference failed");

      setResult({
        label: data.label,
        confidence: data.confidence,
        probabilities: [
          { label: "Normal",    prob: data.probabilities[0] },
          { label: "Pneumonia", prob: data.probabilities[1] },
        ],
        latency_ms: data.latency_ms,
        gradcam_b64: data.gradcam_b64 ?? null,
        model_trained: data.model_trained ?? false,
        warning: data.warning,
      });
      setDropState("done");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setDropState("error");
    }
  }, []);

  const reset = () => {
    setDropState("idle");
    setResult(null);
    setImageUrl(null);
    setFileName(null);
    setError(null);
  };

  return (
    <div className="space-y-5 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      {/* Header */}
      <div className="flex items-start justify-between flex-wrap gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Medical Image Inference</h2>
          <p className="text-muted-foreground font-mono text-sm mt-1">
            Upload any chest X-ray · MedicalCNN · Grad-CAM explainability
          </p>
        </div>
        {dropState !== "idle" && (
          <Button variant="outline" size="sm" onClick={reset} className="font-mono text-xs">
            <RotateCcw className="h-3.5 w-3.5 mr-1.5" />New image
          </Button>
        )}
      </div>

      {/* Info banner */}
      <div className="flex items-start gap-2 p-3 rounded border border-primary/20 bg-primary/5 text-xs font-mono text-muted-foreground">
        <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-primary" />
        The global MedicalCNN is used for inference. Run the simulation first to train it; otherwise predictions use the untrained initialisation.
      </div>

      {/* Drop zone or file info */}
      {dropState === "idle" ? (
        <DropZone onFile={handleFile} state={dropState} />
      ) : dropState === "loading" ? (
        <div className="border-2 border-dashed border-primary/40 bg-primary/5 rounded-xl p-8 flex flex-col items-center gap-3 min-h-[200px] justify-center">
          <Loader2 className="h-10 w-10 text-primary animate-spin" />
          <p className="font-mono text-sm text-muted-foreground">Running PyTorch inference + Grad-CAM...</p>
          {fileName && <p className="text-[11px] font-mono text-muted-foreground/60">{fileName} ({formatFileSize(fileSize)})</p>}
        </div>
      ) : dropState === "error" ? (
        <div className="border-2 border-dashed border-destructive/30 bg-destructive/5 rounded-xl p-8 flex flex-col items-center gap-3">
          <AlertCircle className="h-10 w-10 text-destructive" />
          <p className="font-mono text-sm text-destructive">{error}</p>
          <Button variant="outline" size="sm" onClick={reset} className="font-mono text-xs">Try again</Button>
        </div>
      ) : null}

      {/* Results */}
      {result && imageUrl && <PredictionCard result={result} imageUrl={imageUrl} />}

      {/* How it works */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Microscope className="h-3.5 w-3.5" /> How It Works
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
            {[
              { icon: Upload,  title: "1. Upload",      desc: "Any JPG/PNG chest X-ray image is accepted. Colour or grayscale." },
              { icon: Brain,   title: "2. Preprocess",  desc: "Converted to grayscale, resized to 32×32, normalised to [-1, 1]." },
              { icon: Zap,     title: "3. Forward pass",desc: "MedicalCNN (EfficientNet-B0 style) runs in ~1–5ms on CPU. Softmax → probabilities." },
              { icon: ScanLine,title: "4. Grad-CAM",    desc: "Gradient-weighted activation maps highlight which image regions drove the prediction." },
            ].map(({ icon: Icon, title, desc }) => (
              <div key={title} className="border border-border rounded-lg p-3 bg-secondary/20">
                <div className="flex items-center gap-2 mb-1.5">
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
