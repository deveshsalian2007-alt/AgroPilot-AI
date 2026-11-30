import { useEffect, useState } from "react";
import { AlertTriangle, Check, LoaderCircle } from "lucide-react";
import { useUi } from "../lib/i18n";

const STAGES = ["QUEUED", "GEOSPATIAL_ANALYSIS", "WEATHER", "AI_REPORT"] as const;
const human = (s: string) => s.toLowerCase().replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

export function JobProgress({ stage, startedAt, onCancel }: { stage?: string | null; startedAt: number; onCancel: () => void }) {
  const { t } = useUi();
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const idx = stage ? STAGES.indexOf(stage as (typeof STAGES)[number]) : -1;
  const secs = Math.max(0, Math.round((now - startedAt) / 1000));
  const stageLabel = (s: string) => (t as unknown as Record<string, string>)[`stage_${s}`] ?? human(s);

  return (
    <section aria-live="polite" className="space-y-5" data-testid="progress">
      <div>
        <h2 className="text-[24px] font-bold text-paddy-950">{t.progressTitle}</h2>
        <p className="mt-1 text-sm text-monsoon">{t.progressNote}</p>
      </div>
      <ol className="space-y-3">
        {STAGES.map((s, i) => {
          const done = idx > i;
          const active = idx === i;
          return (
            <li key={s} className={`flex items-center gap-3 text-[15px] ${active ? "font-bold text-paddy-950" : done ? "text-paddy-800" : "text-monsoon/60"}`}>
              <span className={`grid h-7 w-7 shrink-0 place-items-center rounded-full ${done ? "bg-paddy-800 text-white" : active ? "bg-sprout-soft text-paddy-800" : "bg-silt-200"}`}>
                {done ? <Check size={15} aria-hidden /> : active ? <LoaderCircle size={16} className="animate-spin" aria-hidden /> : null}
              </span>
              {stageLabel(s)}
            </li>
          );
        })}
        {idx === -1 && stage && <li className="text-sm text-monsoon">{stageLabel(stage)}</li>}
      </ol>
      <div className="flex items-center justify-between border-t border-silt-200 pt-3 text-sm text-monsoon">
        <span className="num">{t.elapsed}: {Math.floor(secs / 60)}:{String(secs % 60).padStart(2, "0")}</span>
        <button type="button" className="btn-text" onClick={onCancel}>{t.cancel}</button>
      </div>
    </section>
  );
}

export function JobFailed({ code, message, details, onRetry, onEdit }: { code: string; message: string; details: string[]; onRetry: () => void; onEdit: () => void }) {
  const { t } = useUi();
  return (
    <section role="alert" className="space-y-4" data-testid="failed">
      <div className="flex gap-3 rounded-2xl bg-decline-soft p-4">
        <AlertTriangle className="mt-0.5 shrink-0 text-decline" size={22} aria-hidden />
        <div className="min-w-0">
          <h2 className="text-[19px] font-semibold text-decline">{t.failedTitle}</h2>
          <p className="mt-1 text-[15px] text-ink">{message}</p>
          {details.length > 0 && (
            <ul className="mt-2 list-disc pl-5 text-sm text-ink/80">{details.map((d) => <li key={d}>{d}</li>)}</ul>
          )}
          <p className="mt-2 text-xs text-monsoon">{t.errorCode}: <code>{code}</code></p>
        </div>
      </div>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="btn-primary" onClick={onRetry}>{t.retry}</button>
        <button type="button" className="btn-quiet" onClick={onEdit}>{t.edit}</button>
      </div>
    </section>
  );
}
