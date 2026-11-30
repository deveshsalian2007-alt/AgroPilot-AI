import type { ReactNode } from "react";
import { LocateFixed, Sprout, Trash2 } from "lucide-react";
import type { Lang, PolygonGeometry } from "../api/types";
import type { FieldIssue } from "../lib/geo";
import { useUi } from "../lib/i18n";
import { SCENARIOS, type Scenario } from "../api/mock";
import { LIMITS } from "../config";

function Step({ n, title, done, children }: { n: number; title: string; done: boolean; children: ReactNode }) {
  return (
    <li className="relative grid grid-cols-[2rem_1fr] gap-3">
      <span
        aria-hidden
        className={`mt-0.5 grid h-8 w-8 place-items-center rounded-full font-display text-[15px] font-bold ${done ? "bg-paddy-800 text-white" : "bg-white text-paddy-800 ring-2 ring-paddy-800/30"}`}
      >
        {n}
      </span>
      <div className="min-w-0 pb-1">
        <h2 className="mb-2 mt-1 text-[18px] font-semibold text-paddy-950">{title}</h2>
        {children}
      </div>
    </li>
  );
}

export default function PlanPanel(p: {
  field: PolygonGeometry | null;
  hectares: number;
  fieldError: FieldIssue | null;
  outsideRegion: boolean;
  period: { start: string; end: string };
  periodOk: boolean;
  onPeriod: (p: { start: string; end: string }) => void;
  reportLang: Lang;
  onReportLang: (l: Lang) => void;
  onSample: () => void;
  onLocate: () => void;
  onClear: () => void;
  onAnalyse: () => void;
  isMock: boolean;
  scenario: Scenario;
  onScenario: (s: Scenario) => void;
  today: string;
}) {
  const { t } = useUi();
  const ready = !!p.field && !p.fieldError && p.periodOk;
  const scLabel = (s: Scenario) => (t as unknown as Record<string, string>)[`sc_${s}`];

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-[28px] font-bold leading-[1.1] text-paddy-950">{t.introTitle}</h1>
        <p className="mt-2 max-w-[60ch] text-[15px] text-monsoon">{t.introBody}</p>
      </header>

      <ol className="space-y-5">
        <Step n={1} title={t.step1} done={!!p.field && !p.fieldError}>
          <p className="mb-3 text-sm text-monsoon">{t.step1Hint}</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-quiet" onClick={p.onSample}>
              <Sprout size={16} aria-hidden /> {t.useSample}
            </button>
            <button type="button" className="btn-quiet" onClick={p.onLocate}>
              <LocateFixed size={16} aria-hidden /> {t.myLocation}
            </button>
            {p.field && (
              <button type="button" className="btn-text text-decline" onClick={p.onClear}>
                <Trash2 size={15} aria-hidden /> {t.clear}
              </button>
            )}
          </div>
          <div className="mt-3 rounded-xl bg-white px-3 py-2.5 text-sm ring-1 ring-silt-200" data-testid="field-area" aria-live="polite">
            {p.field ? (
              <span>
                {t.area}: <strong className="num">{p.hectares.toFixed(2)} {t.ha}</strong>{" "}
                <span className="num text-monsoon">({(p.hectares * 2.47105).toFixed(2)} {t.acres})</span>
              </span>
            ) : (
              <span className="text-monsoon">{t.noField}</span>
            )}
          </div>
          {p.fieldError && <p className="mt-2 text-sm font-bold text-decline" role="alert">{t[`err${p.fieldError}`]}</p>}
          {p.outsideRegion && !p.fieldError && <p className="mt-2 text-sm text-turmeric">{t.warnRegion}</p>}
        </Step>

        <Step n={2} title={t.step2} done={p.periodOk}>
          <div className="grid grid-cols-2 gap-3">
            <label className="col-span-2 block">
              <span className="field-label">{t.crop}</span>
              <select className="input" value="paddy" onChange={() => {}} aria-describedby="crop-note">
                <option value="paddy">{t.paddy}</option>
              </select>
              <span id="crop-note" className="mt-1 block text-xs text-monsoon">{t.cropNote}</span>
            </label>
            <label className="block">
              <span className="field-label">{t.from}</span>
              <input type="date" className="input num" value={p.period.start} min={LIMITS.earliestStart} max={p.period.end}
                onChange={(e) => p.onPeriod({ ...p.period, start: e.target.value })} />
            </label>
            <label className="block">
              <span className="field-label">{t.to}</span>
              <input type="date" className="input num" value={p.period.end} min={p.period.start} max={p.today}
                onChange={(e) => p.onPeriod({ ...p.period, end: e.target.value })} />
            </label>
          </div>
          {!p.periodOk && <p className="mt-2 text-sm font-bold text-decline" role="alert">{t.errPeriod}</p>}
        </Step>

        <Step n={3} title={t.step3} done>
          <div className="inline-flex rounded-xl bg-white p-1 ring-1 ring-silt-200" role="radiogroup" aria-label={t.step3}>
            {(["en", "ta"] as const).map((l) => (
              <button key={l} type="button" role="radio" aria-checked={p.reportLang === l} onClick={() => p.onReportLang(l)}
                className={`rounded-lg px-4 py-1.5 text-sm font-bold ${p.reportLang === l ? "bg-paddy-800 text-white" : "text-paddy-900"}`}>
                {l === "en" ? t.langEn : t.langTa}
              </button>
            ))}
          </div>
          <p className="mt-2 text-xs text-monsoon">{t.langNote}</p>
        </Step>
      </ol>

      {p.isMock && (
        <label className="block rounded-xl border border-dashed border-turmeric/60 bg-turmeric-soft/60 p-3">
          <span className="field-label text-turmeric">{t.scenario}</span>
          <select className="input" value={p.scenario} onChange={(e) => p.onScenario(e.target.value as Scenario)} data-testid="scenario">
            {SCENARIOS.map((s) => <option key={s} value={s}>{scLabel(s)}</option>)}
          </select>
        </label>
      )}

      <button type="button" className="btn-primary w-full" disabled={!ready} onClick={p.onAnalyse} data-testid="analyse">
        {t.analyse}
      </button>
    </div>
  );
}
