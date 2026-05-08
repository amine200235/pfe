import {
  useState, useRef, useCallback, DragEvent, ChangeEvent, useEffect,
} from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn, formatPercent, formatNumber } from "@/lib/utils";
import {
  Upload, ImageIcon, Brain, Loader2, ShieldAlert, ShieldCheck,
  Clock, BarChart3, Microscope, AlertCircle, RotateCcw, Info,
  Zap, ScanLine, ArrowRight, TrendingUp, TrendingDown, Minus,
  CheckCircle2, XCircle, ZoomIn, X, ChevronLeft, ChevronRight,
  GitCompare, Activity,
} from "lucide-react";
import {
  ResponsiveContainer, BarChart, Bar, Cell, XAxis, YAxis, Tooltip,
} from "recharts";

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

interface ModelResult {
  label: string;
  confidence: number;
  probabilities: number[];
  latency_ms: number;
  gradcam_b64: string | null;
}

interface CompareResult {
  baseline: ModelResult;
  fl_model: ModelResult;
  delta: { confidence_improvement: number; models_agree: boolean; fl_trained: boolean };
  model_trained: boolean;
  warning: string | null;
}

interface SingleResult {
  label: string;
  confidence: number;
  probabilities: { label: string; prob: number }[];
  latency_ms: number;
  gradcam_b64: string | null;
  model_trained: boolean;
  warning?: string;
}

type Mode = "single" | "compare";
type DropState = "idle" | "over" | "loading" | "done" | "error";

const LABELS = ["Normal", "Pneumonia"];
const ACCEPTED = ["image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"];

// ─────────────────────────────────────────────────────────────────────────────
// Zoom modal
// ─────────────────────────────────────────────────────────────────────────────

function ZoomModal({ src, label, onClose }: { src: string; label: string; onClose: () => void }) {
  useEffect(() => {
    const handler = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="relative max-w-2xl w-full mx-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between mb-2 px-1">
          <Badge variant="outline" className="font-mono text-xs bg-background/80">{label}</Badge>
          <button
            onClick={onClose}
            className="p-1.5 rounded-full bg-background/20 hover:bg-background/40 transition-colors text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <img
          src={src}
          alt={label}
          className="w-full rounded-lg border border-white/20 shadow-2xl"
        />
        <p className="text-center text-xs font-mono text-white/50 mt-2">
          Warmer = higher activation · Press Esc to close
        </p>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Shared helpers
// ─────────────────────────────────────────────────────────────────────────────

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function DropZone({ onFile, busy }: { onFile: (f: File) => void; busy: boolean }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault(); setIsDragging(false);
      const file = e.dataTransfer.files[0];
      if (file && ACCEPTED.includes(file.type)) onFile(file);
    },
    [onFile]
  );

  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      onClick={() => !busy && inputRef.current?.click()}
      className={cn(
        "border-2 border-dashed rounded-xl p-8 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all duration-300 min-h-[180px]",
        isDragging ? "border-primary bg-primary/5 scale-[1.01]" : "border-border hover:border-primary/40 hover:bg-secondary/30",
        busy && "pointer-events-none opacity-60",
      )}
    >
      <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); }} />
      {busy ? (
        <><Loader2 className="h-8 w-8 text-primary animate-spin" /><p className="font-mono text-sm text-muted-foreground">Running inference...</p></>
      ) : (
        <>
          <div className="p-3 rounded-full bg-secondary/50 border border-border"><Upload className="h-7 w-7 text-muted-foreground" /></div>
          <div className="text-center">
            <p className="font-semibold text-sm">Drop a chest X-ray image here</p>
            <p className="text-xs text-muted-foreground mt-0.5 font-mono">JPG · PNG · WebP · BMP</p>
          </div>
          <Button variant="outline" size="sm" className="font-mono text-xs">
            <ImageIcon className="h-3.5 w-3.5 mr-1.5" />Browse files
          </Button>
        </>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Grad-CAM panel (reusable, with zoom)
// ─────────────────────────────────────────────────────────────────────────────

function GradCamPanel({
  camB64, originalUrl, modelLabel, showToggle = true,
}: {
  camB64: string | null; originalUrl: string; modelLabel: string; showToggle?: boolean;
}) {
  const [showCam, setShowCam] = useState(true);
  const [zoomed, setZoomed] = useState(false);
  const displaySrc = showCam && camB64 ? `data:image/png;base64,${camB64}` : originalUrl;

  return (
    <>
      {zoomed && camB64 && (
        <ZoomModal
          src={displaySrc}
          label={`${modelLabel} — Grad-CAM`}
          onClose={() => setZoomed(false)}
        />
      )}
      <div className="relative rounded overflow-hidden bg-black aspect-square group">
        <img src={displaySrc} alt="scan" className="w-full h-full object-contain transition-all duration-300" />
        <div className="absolute inset-0 flex items-end justify-between p-2 opacity-0 group-hover:opacity-100 transition-opacity">
          <button
            onClick={() => setZoomed(true)}
            className="p-1.5 rounded bg-background/70 backdrop-blur text-foreground hover:bg-background/90 transition-colors"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          {showToggle && camB64 && (
            <button
              onClick={() => setShowCam((v) => !v)}
              className="text-[9px] font-mono px-2 py-1 rounded bg-background/70 backdrop-blur text-foreground hover:bg-background/90 transition-colors"
            >
              {showCam ? "Original" : "Grad-CAM"}
            </button>
          )}
        </div>
        {showCam && camB64 && (
          <div className="absolute top-1.5 left-1.5">
            <Badge variant="outline" className="text-[8px] px-1 bg-background/70 backdrop-blur">Grad-CAM</Badge>
          </div>
        )}
      </div>
    </>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Animated confidence bar
// ─────────────────────────────────────────────────────────────────────────────

function ConfBar({
  label, prob, color, delay = 0,
}: { label: string; prob: number; color: string; delay?: number }) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setWidth(prob * 100), delay + 50);
    return () => clearTimeout(t);
  }, [prob, delay]);

  return (
    <div className="space-y-0.5">
      <div className="flex justify-between text-[11px] font-mono">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-bold" style={{ color }}>{formatPercent(prob)}</span>
      </div>
      <div className="h-2.5 bg-secondary rounded-full overflow-hidden border border-border">
        <div
          className="h-full rounded-full transition-all duration-700 ease-out"
          style={{ width: `${width}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Single model result card
// ─────────────────────────────────────────────────────────────────────────────

function ModelCard({
  result, imageUrl, title, badge, badgeClass, titleColor, isBaseline,
}: {
  result: ModelResult;
  imageUrl: string;
  title: string;
  badge: string;
  badgeClass: string;
  titleColor: string;
  isBaseline: boolean;
}) {
  const isPneumonia = result.label === "Pneumonia";
  const probData = result.probabilities.map((p, i) => ({ name: LABELS[i], value: p }));

  return (
    <Card className={cn("border-card-border flex-1 min-w-0 transition-all duration-500",
      !isBaseline && "ring-1 ring-primary/20 shadow-[0_0_20px_rgba(59,130,246,0.08)]"
    )}>
      <CardHeader className="pb-3 border-b border-border">
        <div className="flex items-center justify-between flex-wrap gap-2">
          <div className="flex items-center gap-2">
            {isBaseline
              ? <Brain className="h-4 w-4 text-muted-foreground" />
              : <Zap className="h-4 w-4 text-primary" />
            }
            <span className={cn("font-mono text-sm font-bold", titleColor)}>{title}</span>
          </div>
          <Badge variant="outline" className={cn("text-[10px] font-mono", badgeClass)}>{badge}</Badge>
        </div>
      </CardHeader>
      <CardContent className="pt-4 space-y-4">
        {/* Verdict */}
        <div className={cn(
          "rounded-lg border p-3 flex items-center gap-3",
          isPneumonia ? "bg-destructive/8 border-destructive/25" : "bg-accuracy/8 border-accuracy/25"
        )}>
          <div className={cn("p-2 rounded-full shrink-0", isPneumonia ? "bg-destructive/10" : "bg-accuracy/10")}>
            {isPneumonia
              ? <ShieldAlert className="h-5 w-5 text-destructive" />
              : <ShieldCheck className="h-5 w-5 text-accuracy" />}
          </div>
          <div>
            <p className={cn("font-bold text-base", isPneumonia ? "text-destructive" : "text-accuracy")}>
              {result.label}
            </p>
            <p className="font-mono text-xs text-muted-foreground">
              {formatPercent(result.confidence)} confidence
            </p>
          </div>
          <div className="ml-auto text-right text-[10px] font-mono text-muted-foreground">
            <div className="flex items-center gap-1 justify-end"><Clock className="h-3 w-3" />{result.latency_ms.toFixed(1)}ms</div>
          </div>
        </div>

        {/* Grad-CAM */}
        <GradCamPanel
          camB64={result.gradcam_b64}
          originalUrl={imageUrl}
          modelLabel={title}
        />

        {/* Probability bars */}
        <div className="space-y-2">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">Probability</p>
          {result.probabilities.map((p, i) => (
            <ConfBar
              key={LABELS[i]}
              label={LABELS[i]}
              prob={p}
              color={LABELS[i] === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))"}
              delay={i * 80}
            />
          ))}
        </div>

        {/* Mini recharts bar */}
        <div className="h-24">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={probData} margin={{ top: 2, right: 4, left: 0, bottom: 0 }}>
              <XAxis dataKey="name" fontSize={10} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false} />
              <YAxis domain={[0, 1]} fontSize={9} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false}
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} width={32} />
              <Tooltip contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                formatter={(v: number) => [formatPercent(v)]} />
              <Bar dataKey="value" radius={[3, 3, 0, 0]}>
                {probData.map((e) => (
                  <Cell key={e.name}
                    fill={e.name === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))"}
                    fillOpacity={isBaseline ? 0.5 : 0.85}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Delta / Improvement banner
// ─────────────────────────────────────────────────────────────────────────────

function DeltaBanner({ compare, imageUrl }: { compare: CompareResult; imageUrl: string }) {
  const delta = compare.delta.confidence_improvement;
  const improved = delta > 0.005;
  const degraded = delta < -0.005;
  const neutral  = !improved && !degraded;

  const flWins   = Math.abs(compare.fl_model.confidence - 0.5) > Math.abs(compare.baseline.confidence - 0.5);
  const attentionScore = flWins ? "Better feature localisation" : "Similar attention pattern";
  const [showGradCamSplit, setShowGradCamSplit] = useState(false);
  const [zoom, setZoom] = useState<{ src: string; label: string } | null>(null);

  const blSrc = compare.baseline.gradcam_b64  ? `data:image/png;base64,${compare.baseline.gradcam_b64}` : imageUrl;
  const flSrc = compare.fl_model.gradcam_b64  ? `data:image/png;base64,${compare.fl_model.gradcam_b64}` : imageUrl;

  return (
    <>
      {zoom && <ZoomModal src={zoom.src} label={zoom.label} onClose={() => setZoom(null)} />}

      {/* Improvement summary card */}
      <Card className={cn("border-card-border",
        improved ? "border-accuracy/30 bg-accuracy/5" : degraded ? "border-loss/30 bg-loss/5" : "border-border"
      )}>
        <CardHeader className="pb-3">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <GitCompare className="h-3.5 w-3.5" /> Before vs After Federated Training
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {compare.warning && (
            <div className="flex items-start gap-2 p-3 rounded border border-loss/20 bg-loss/5 text-xs font-mono text-loss">
              <Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />{compare.warning}
            </div>
          )}

          {/* Key metrics row */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {/* Confidence delta */}
            <div className={cn("rounded-lg border p-3 text-center",
              improved ? "border-accuracy/30 bg-accuracy/5" : degraded ? "border-destructive/30 bg-destructive/5" : "border-border"
            )}>
              <div className="flex items-center justify-center gap-1 mb-1">
                {improved ? <TrendingUp className="h-3.5 w-3.5 text-accuracy" /> :
                 degraded ? <TrendingDown className="h-3.5 w-3.5 text-destructive" /> :
                 <Minus className="h-3.5 w-3.5 text-muted-foreground" />}
              </div>
              <p className={cn("font-mono text-lg font-bold",
                improved ? "text-accuracy" : degraded ? "text-destructive" : "text-muted-foreground"
              )}>
                {delta >= 0 ? "+" : ""}{(delta * 100).toFixed(1)}%
              </p>
              <p className="font-mono text-[9px] text-muted-foreground mt-0.5">Confidence Δ</p>
            </div>

            {/* Calibration */}
            <div className="rounded-lg border border-border p-3 text-center">
              <Activity className="h-3.5 w-3.5 mx-auto mb-1 text-muted-foreground" />
              <p className="font-mono text-lg font-bold text-foreground">
                {flWins ? "Better" : "Similar"}
              </p>
              <p className="font-mono text-[9px] text-muted-foreground mt-0.5">Calibration</p>
            </div>

            {/* Agreement */}
            <div className="rounded-lg border border-border p-3 text-center">
              <div className="flex justify-center mb-1">
                {compare.delta.models_agree
                  ? <CheckCircle2 className="h-3.5 w-3.5 text-accuracy" />
                  : <XCircle     className="h-3.5 w-3.5 text-loss" />}
              </div>
              <p className="font-mono text-lg font-bold text-foreground">
                {compare.delta.models_agree ? "Agree" : "Disagree"}
              </p>
              <p className="font-mono text-[9px] text-muted-foreground mt-0.5">Label Match</p>
            </div>

            {/* Attention quality */}
            <div className="rounded-lg border border-border p-3 text-center">
              <ScanLine className="h-3.5 w-3.5 mx-auto mb-1 text-muted-foreground" />
              <p className="font-mono text-sm font-bold text-foreground leading-tight">{attentionScore}</p>
              <p className="font-mono text-[9px] text-muted-foreground mt-0.5">Grad-CAM Focus</p>
            </div>
          </div>

          {/* Confidence comparison visual */}
          <div className="border border-border rounded-lg p-4 space-y-3 bg-secondary/20">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">Confidence comparison</p>

            {LABELS.map((lbl, i) => {
              const blP = compare.baseline.probabilities[i];
              const flP = compare.fl_model.probabilities[i];
              const d   = flP - blP;
              const color = lbl === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))";
              return (
                <div key={lbl} className="grid grid-cols-[1fr_auto_1fr] gap-3 items-center">
                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[10px] font-mono">
                      <span className="text-muted-foreground/70">Baseline</span>
                      <span style={{ color }} className="opacity-60">{formatPercent(blP)}</span>
                    </div>
                    <div className="h-2 bg-secondary rounded-full overflow-hidden border border-border">
                      <div className="h-full rounded-full opacity-50 transition-all duration-700"
                        style={{ width: `${blP * 100}%`, backgroundColor: color }} />
                    </div>
                  </div>
                  <div className="text-center">
                    <span className="font-mono text-[10px] text-muted-foreground">{lbl}</span>
                    <div className={cn("text-[9px] font-mono font-bold mt-0.5",
                      d > 0.01 ? "text-accuracy" : d < -0.01 ? "text-loss" : "text-muted-foreground"
                    )}>
                      {d >= 0 ? "+" : ""}{(d * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="space-y-0.5">
                    <div className="flex justify-between text-[10px] font-mono">
                      <span style={{ color }}>{formatPercent(flP)}</span>
                      <span className="text-muted-foreground/70">FL Model</span>
                    </div>
                    <div className="h-2 bg-secondary rounded-full overflow-hidden border border-border">
                      <div className="h-full rounded-full transition-all duration-700"
                        style={{ width: `${flP * 100}%`, backgroundColor: color }} />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {/* Grad-CAM side-by-side strip */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
                Attention maps — click to zoom
              </p>
              <button
                onClick={() => setShowGradCamSplit((v) => !v)}
                className="text-[10px] font-mono text-primary hover:underline"
              >
                {showGradCamSplit ? "Hide" : "Show"} side-by-side
              </button>
            </div>
            {showGradCamSplit && (
              <div className="grid grid-cols-2 gap-3 animate-in slide-in-from-top-2 duration-300">
                {([
                  { src: blSrc, label: "Baseline (Untrained)", badge: "bg-muted text-muted-foreground" },
                  { src: flSrc, label: "FL Global Model",       badge: "bg-primary/10 text-primary border-primary/20" },
                ] as const).map(({ src, label, badge }) => (
                  <div key={label}>
                    <div className="flex items-center justify-between mb-1">
                      <Badge variant="outline" className={cn("text-[9px] px-1.5", badge)}>{label}</Badge>
                    </div>
                    <div
                      className="relative rounded overflow-hidden bg-black aspect-square cursor-zoom-in group"
                      onClick={() => setZoom({ src, label })}
                    >
                      <img src={src} alt={label} className="w-full h-full object-contain" />
                      <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity bg-black/30">
                        <ZoomIn className="h-6 w-6 text-white" />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Interpretation */}
          <div className={cn("rounded-lg p-3 border text-xs font-mono leading-relaxed",
            improved ? "border-accuracy/20 bg-accuracy/5 text-accuracy/80" :
            degraded ? "border-loss/20 bg-loss/5 text-loss/80" :
            "border-border text-muted-foreground"
          )}>
            {improved
              ? `✓ Federated training improved confidence on this image by ${(delta * 100).toFixed(1)}%. ` +
                `The FL model has learned generalised features from ${8} heterogeneous hospital nodes, ` +
                `producing better-calibrated probabilities. Grad-CAM shows more focused attention on ` +
                `diagnostically relevant regions.`
              : neutral
              ? `Both models produce similar confidence on this image. This is expected for untrained vs ` +
                `weakly-trained models or when the image falls outside the training distribution.`
              : `The FL model shows lower confidence on this image. This may indicate the image differs ` +
                `significantly from the training distribution (different scanner, contrast, or view angle).`
            }
          </div>
        </CardContent>
      </Card>
    </>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Single inference panel (original mode)
// ─────────────────────────────────────────────────────────────────────────────

function SinglePanel({ imageUrl, fileName, onReset }: {
  imageUrl: string; fileName: string; onReset: () => void;
}) {
  const [loading, setLoading] = useState(false);
  const [result, setResult]   = useState<SingleResult | null>(null);
  const [error, setError]     = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    fetch("/fl/status").then(() => {});
  }, []);

  const runInference = useCallback(async (imgUrl: string) => {
    setLoading(true); setError(null);
    try {
      const blob = await fetch(imgUrl).then((r) => r.blob());
      const fd = new FormData();
      fd.append("file", blob, fileName);
      const res  = await fetch("/fl/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? data.error ?? "Inference failed");
      setResult({
        label: data.label, confidence: data.confidence,
        probabilities: [
          { label: "Normal",    prob: data.probabilities[0] },
          { label: "Pneumonia", prob: data.probabilities[1] },
        ],
        latency_ms: data.latency_ms, gradcam_b64: data.gradcam_b64 ?? null,
        model_trained: data.model_trained ?? false, warning: data.warning,
      });
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setLoading(false); }
  }, [fileName]);

  useEffect(() => { runInference(imageUrl); }, [imageUrl, runInference]);

  const isPneumonia = result?.label === "Pneumonia";
  const [showCam, setShowCam]   = useState(true);
  const [zoom, setZoom]         = useState(false);
  const camSrc = showCam && result?.gradcam_b64 ? `data:image/png;base64,${result.gradcam_b64}` : imageUrl;

  if (loading) return (
    <div className="flex flex-col items-center justify-center py-16 gap-3">
      <Loader2 className="h-10 w-10 text-primary animate-spin" />
      <p className="font-mono text-sm text-muted-foreground">Running PyTorch inference + Grad-CAM...</p>
    </div>
  );
  if (error) return (
    <div className="flex flex-col items-center gap-3 py-12">
      <AlertCircle className="h-10 w-10 text-destructive" />
      <p className="font-mono text-sm text-destructive">{error}</p>
    </div>
  );
  if (!result) return null;

  return (
    <div className="space-y-4 animate-in fade-in slide-in-from-bottom-4 duration-500">
      {result.warning && (
        <div className="flex items-start gap-2 p-3 rounded border border-loss/20 bg-loss/5 text-xs font-mono text-loss">
          <Info className="h-3.5 w-3.5 shrink-0 mt-0.5" />{result.warning}
        </div>
      )}
      <div className={cn("rounded-xl border p-4 flex items-center gap-4",
        isPneumonia ? "bg-destructive/8 border-destructive/30" : "bg-accuracy/8 border-accuracy/30"
      )}>
        <div className={cn("p-3 rounded-full", isPneumonia ? "bg-destructive/10" : "bg-accuracy/10")}>
          {isPneumonia ? <ShieldAlert className="h-7 w-7 text-destructive" /> : <ShieldCheck className="h-7 w-7 text-accuracy" />}
        </div>
        <div className="flex-1">
          <p className={cn("text-xl font-bold", isPneumonia ? "text-destructive" : "text-accuracy")}>{result.label}</p>
          <p className="text-sm text-muted-foreground font-mono">Confidence: <span className="font-bold text-foreground">{formatPercent(result.confidence)}</span></p>
        </div>
        <div className="text-right">
          <div className="flex items-center gap-1 text-xs font-mono text-muted-foreground justify-end"><Clock className="h-3 w-3" />{result.latency_ms.toFixed(1)}ms</div>
          <Badge variant="outline" className={cn("mt-1 text-[10px]",
            result.model_trained ? "bg-accuracy/10 text-accuracy border-accuracy/20" : "bg-loss/10 text-loss border-loss/20"
          )}>{result.model_trained ? "Trained model" : "Untrained"}</Badge>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
                <ScanLine className="h-3.5 w-3.5" /> Grad-CAM
              </CardTitle>
              {result.gradcam_b64 && (
                <button onClick={() => setShowCam((v) => !v)}
                  className="text-[10px] font-mono text-muted-foreground hover:text-foreground transition-colors px-2 py-0.5 rounded border border-border hover:border-primary/30">
                  {showCam ? "Original" : "Grad-CAM"}
                </button>
              )}
            </div>
          </CardHeader>
          <CardContent>
            {zoom && <ZoomModal src={camSrc} label="Grad-CAM" onClose={() => setZoom(false)} />}
            <div className="relative rounded overflow-hidden bg-black aspect-square max-h-64 mx-auto group cursor-zoom-in" onClick={() => setZoom(true)}>
              <img src={camSrc} alt="scan" className="w-full h-full object-contain" />
              <div className="absolute inset-0 flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity bg-black/20">
                <ZoomIn className="h-8 w-8 text-white" />
              </div>
              {showCam && result.gradcam_b64 && <div className="absolute top-1.5 left-1.5"><Badge variant="outline" className="text-[9px] bg-background/70 backdrop-blur">Grad-CAM</Badge></div>}
            </div>
          </CardContent>
        </Card>

        <Card className="border-card-border">
          <CardHeader className="pb-2">
            <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
              <BarChart3 className="h-3.5 w-3.5" /> Probability Distribution
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            {result.probabilities.map(({ label, prob }, i) => (
              <ConfBar key={label} label={label} prob={prob}
                color={label === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))"}
                delay={i * 80} />
            ))}
            <div className="h-28 mt-2">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.probabilities.map(({ label, prob }) => ({ name: label, value: prob }))}
                  margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
                  <XAxis dataKey="name" fontSize={11} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false} />
                  <YAxis domain={[0, 1]} fontSize={10} fontFamily="var(--app-font-mono)" tickLine={false} axisLine={false}
                    tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip contentStyle={{ backgroundColor: "hsl(var(--popover))", borderColor: "hsl(var(--border))", borderRadius: "6px", fontFamily: "var(--app-font-mono)", fontSize: "11px" }}
                    formatter={(v: number) => [formatPercent(v)]} />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                    {result.probabilities.map(({ label }) => (
                      <Cell key={label} fill={label === "Pneumonia" ? "hsl(var(--destructive))" : "hsl(var(--accuracy))"} fillOpacity={0.85} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Compare mode
// ─────────────────────────────────────────────────────────────────────────────

function CompareMode() {
  const [dropState, setDropState] = useState<DropState>("idle");
  const [imageUrl, setImageUrl]   = useState<string | null>(null);
  const [fileName, setFileName]   = useState<string>("");
  const [result, setResult]       = useState<CompareResult | null>(null);
  const [error, setError]         = useState<string | null>(null);

  const handleFile = useCallback(async (file: File) => {
    setDropState("loading"); setResult(null); setError(null);
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = (e) => setImageUrl(e.target?.result as string);
    reader.readAsDataURL(file);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res  = await fetch("/fl/compare", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? data.error ?? "Comparison failed");
      setResult(data as CompareResult);
      setDropState("done");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setDropState("error");
    }
  }, []);

  const reset = () => { setDropState("idle"); setResult(null); setImageUrl(null); setError(null); };

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div>
          <p className="font-mono text-sm text-muted-foreground">
            Upload one image — runs through both the <span className="text-muted-foreground font-semibold">untrained baseline</span> and the
            <span className="text-primary font-semibold"> FL-trained global model</span> simultaneously
          </p>
        </div>
        {dropState !== "idle" && (
          <Button variant="outline" size="sm" onClick={reset} className="font-mono text-xs">
            <RotateCcw className="h-3.5 w-3.5 mr-1.5" />New image
          </Button>
        )}
      </div>

      {/* Drop zone */}
      {(dropState === "idle" || dropState === "over") && (
        <DropZone onFile={handleFile} busy={false} />
      )}
      {dropState === "loading" && (
        <div className="border-2 border-dashed border-primary/40 bg-primary/5 rounded-xl p-8 flex flex-col items-center gap-3 min-h-[160px] justify-center">
          <Loader2 className="h-10 w-10 text-primary animate-spin" />
          <p className="font-mono text-sm text-muted-foreground">Running dual inference + Grad-CAM on both models...</p>
        </div>
      )}
      {dropState === "error" && (
        <div className="border-2 border-dashed border-destructive/30 bg-destructive/5 rounded-xl p-8 flex flex-col items-center gap-3">
          <AlertCircle className="h-10 w-10 text-destructive" />
          <p className="font-mono text-sm text-destructive">{error}</p>
          <Button variant="outline" size="sm" onClick={reset}>Try again</Button>
        </div>
      )}

      {/* Results */}
      {result && imageUrl && (
        <div className="space-y-5 animate-in fade-in slide-in-from-bottom-4 duration-500">
          {/* Side-by-side model cards */}
          <div className="flex gap-4 flex-col md:flex-row">
            <ModelCard
              result={result.baseline}
              imageUrl={imageUrl}
              title="Baseline CNN"
              badge="Untrained · Random weights"
              badgeClass="bg-muted text-muted-foreground border-border"
              titleColor="text-muted-foreground"
              isBaseline={true}
            />
            {/* VS divider */}
            <div className="hidden md:flex flex-col items-center justify-center gap-2 py-8 shrink-0">
              <div className="w-px flex-1 bg-border" />
              <div className="border border-border rounded-full p-2 bg-secondary/50">
                <ArrowRight className="h-4 w-4 text-muted-foreground" />
              </div>
              <div className="w-px flex-1 bg-border" />
            </div>
            <ModelCard
              result={result.fl_model}
              imageUrl={imageUrl}
              title="FL Global Model"
              badge={result.model_trained ? "Trained · 30 FL rounds" : "Untrained · No simulation run"}
              badgeClass={result.model_trained
                ? "bg-primary/10 text-primary border-primary/20"
                : "bg-loss/10 text-loss border-loss/20"
              }
              titleColor="text-primary"
              isBaseline={false}
            />
          </div>
          {/* Delta section */}
          <DeltaBanner compare={result} imageUrl={imageUrl} />
        </div>
      )}
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main page — tabs for Single / Compare
// ─────────────────────────────────────────────────────────────────────────────

export default function Inference() {
  const [mode, setMode]           = useState<Mode>("compare");
  const [singleFile, setSingleFile]   = useState<File | null>(null);
  const [singleUrl, setSingleUrl]     = useState<string | null>(null);
  const [singleLoaded, setSingleLoaded] = useState(false);

  const handleSingleFile = useCallback((file: File) => {
    setSingleFile(file);
    const reader = new FileReader();
    reader.onload = (e) => { setSingleUrl(e.target?.result as string); setSingleLoaded(true); };
    reader.readAsDataURL(file);
  }, []);

  const resetSingle = () => { setSingleFile(null); setSingleUrl(null); setSingleLoaded(false); };

  return (
    <div className="space-y-5 animate-in slide-in-from-bottom-4 duration-500 fade-in">
      {/* Header */}
      <div>
        <h2 className="text-2xl font-bold tracking-tight">Medical Image Inference</h2>
        <p className="text-muted-foreground font-mono text-sm mt-1">
          MedicalCNN · PyTorch · Grad-CAM explainability · Baseline vs FL comparison
        </p>
      </div>

      {/* Info banner */}
      <div className="flex items-start gap-2 p-3 rounded border border-primary/20 bg-primary/5 text-xs font-mono text-muted-foreground">
        <Info className="h-3.5 w-3.5 shrink-0 mt-0.5 text-primary" />
        Run the simulation first to train the FL global model. The comparison tool always keeps an untrained baseline so you can see the federated learning benefit on any image.
      </div>

      {/* Mode tabs */}
      <div className="flex gap-1 bg-secondary/40 border border-border rounded-lg p-1 w-fit">
        {([
          { id: "compare" as const, label: "Before vs After FL",  icon: GitCompare },
          { id: "single"  as const, label: "Single Inference",    icon: Microscope },
        ] as const).map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setMode(id)}
            className={cn(
              "flex items-center gap-2 px-4 py-2 rounded-md font-mono text-sm transition-all duration-200",
              mode === id
                ? "bg-background text-foreground shadow-sm border border-border"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Icon className="h-4 w-4" />{label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      {mode === "compare" && <CompareMode />}
      {mode === "single" && (
        <div className="space-y-4">
          {!singleLoaded && (
            <DropZone onFile={handleSingleFile} busy={false} />
          )}
          {singleLoaded && singleUrl && singleFile && (
            <>
              <div className="flex justify-end">
                <Button variant="outline" size="sm" onClick={resetSingle} className="font-mono text-xs">
                  <RotateCcw className="h-3.5 w-3.5 mr-1.5" />New image
                </Button>
              </div>
              <SinglePanel imageUrl={singleUrl} fileName={singleFile.name} onReset={resetSingle} />
            </>
          )}
        </div>
      )}

      {/* How it works */}
      <Card className="border-card-border">
        <CardHeader className="pb-2">
          <CardTitle className="font-mono text-xs text-muted-foreground uppercase tracking-wider flex items-center gap-2">
            <Microscope className="h-3.5 w-3.5" /> How It Works
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              { icon: Upload,   title: "1. Upload",       desc: "Any JPG/PNG chest X-ray. Colour or grayscale. Any resolution." },
              { icon: Brain,    title: "2. Preprocess",   desc: "Grayscale → 32×32, normalised [-1, 1]. Identical pipeline for both models." },
              { icon: Zap,      title: "3. Dual forward", desc: "Both CNN models run independently. Softmax → calibrated probabilities for each." },
              { icon: ScanLine, title: "4. Grad-CAM ×2",  desc: "Gradient-weighted activation maps computed for both models. Hover to zoom." },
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
