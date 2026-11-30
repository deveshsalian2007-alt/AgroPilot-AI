import { useEffect, useState } from "react";
import { CloudRain, Droplets, Image as ImageIcon, Leaf, Printer, Volume2, Square } from "lucide-react";
import type { Lang } from "../api/types";
import type { ViewModel } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { fmtDate } from "../lib/format";

const ICONS: Record<string, typeof Leaf> = { ndvi: Leaf, flood_analysis: Droplets, weather: CloudRain, imagery_quality: ImageIcon };

function voiceFor(lang: Lang) {
  try {
    return window.speechSynthesis?.getVoices().find((v) => v.lang.toLowerCase().startsWith(lang)) ?? null;
  } catch {
    return null;
  }
}

export default function ReportTab({ v, preferred }: { v: ViewModel; preferred: Lang }) {
  const { t, lang: uiLang } = useUi();
  const available = (["en", "ta"] as Lang[]).filter((l) => v.reports[l]);
  const [lang, setLang] = useState<Lang>(available.includes(preferred) ? preferred : available[0] ?? preferred);
  const [speaking, setSpeaking] = useState(false);
  const [, rerender] = useState(0);
  const report = v.reports[lang] ?? null;

  useEffect(() => {
    const synth = window.speechSynthesis;
    if (!synth) return;
    const h = () => rerender((n) => n + 1);
    synth.addEventListener("voiceschanged", h);
    return () => {
      synth.removeEventListener("voiceschanged", h);
      synth.cancel();
    };
  }, []);

  const speak = () => {
    const synth = window.speechSynthesis;
    if (!synth || !report) return;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    const text = [report.summary, ...report.findings.map((f) => `${f.observation} ${f.interpretation}`), ...report.disclaimers].join(" ");
    const u = new SpeechSynthesisUtterance(text);
    const voice = voiceFor(lang);
    if (voice) u.voice = voice;
    u.lang = lang === "ta" ? "ta-IN" : "en-IN";
    u.rate = 0.95;
    u.onend = u.onerror = () => setSpeaking(false);
    synth.cancel();
    synth.speak(u);
    setSpeaking(true);
  };
  const label = (k: string) => (t as unknown as Record<string, string>)[`ind_${k}`] ?? k.replace(/_/g, " ");

  return (
    <div className="space-y-4" data-testid="report">
      <div className="no-print flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-xl bg-white p-1 ring-1 ring-silt-200" role="tablist" aria-label={t.step3}>
          {(["en", "ta"] as Lang[]).map((l) => (
            <button key={l} type="button" role="tab" aria-selected={lang === l}
              onClick={() => { window.speechSynthesis?.cancel(); setSpeaking(false); setLang(l); }}
              className={`rounded-lg px-4 py-1.5 text-sm font-bold ${lang === l ? "bg-paddy-800 text-white" : "text-paddy-900"}`}>
              {l === "en" ? t.langEn : t.langTa}
            </button>
          ))}
        </div>
        <div className="flex gap-1">
          {report && voiceFor(lang) && (
            <button type="button" className="btn-text" onClick={speak}>
              {speaking ? <Square size={15} aria-hidden /> : <Volume2 size={16} aria-hidden />} {speaking ? t.stop : t.listen}
            </button>
          )}
          <button type="button" className="btn-text" onClick={() => window.print()}>
            <Printer size={16} aria-hidden /> {t.print}
          </button>
        </div>
      </div>

      {!report ? (
        <p className="panel text-sm text-monsoon">{t.reportMissing}</p>
      ) : (
        <article lang={lang} className={lang === "ta" ? "font-tamil" : ""}>
          <section className="panel">
            <h3 className="panel-title mb-1">{t.reportSummary}</h3>
            <p className="max-w-[65ch] text-[16px] leading-relaxed" data-testid="report-summary">{report.summary}</p>
            <p className="mt-2 text-xs text-monsoon">{report.generation_mode === "llm" ? t.modeLlm : t.modeTemplate}</p>
          </section>

          <ul className="mt-4 space-y-3">
            {report.findings.map((f) => {
              const Icon = ICONS[f.indicator] ?? Leaf;
              return (
                <li key={f.indicator + f.observation} className="panel">
                  <div className="mb-2 flex items-center justify-between gap-2">
                    <h4 className="flex items-center gap-2 font-display text-[16px] font-semibold text-paddy-950">
                      <Icon size={18} className="text-paddy-700" aria-hidden /> {label(f.indicator)}
                    </h4>
                    {f.observation_date && <span className="num text-xs text-monsoon">{fmtDate(f.observation_date, uiLang)}</span>}
                  </div>
                  <dl className="grid gap-2 text-[14.5px] leading-relaxed sm:grid-cols-2 sm:gap-4">
                    <div>
                      <dt className="text-xs font-bold text-monsoon">{t.measured}</dt>
                      <dd>{f.observation}</dd>
                    </div>
                    <div className="border-silt-200 sm:border-l sm:pl-4">
                      <dt className="text-xs font-bold text-monsoon">{t.meaning}</dt>
                      <dd>{f.interpretation}</dd>
                    </div>
                  </dl>
                </li>
              );
            })}
          </ul>

          {report.limitations.length > 0 && (
            <section className="mt-4 rounded-2xl bg-turmeric-soft/70 p-4">
              <h3 className="mb-1.5 font-display text-[16px] font-semibold text-turmeric">{t.limitations}</h3>
              <ul className="list-disc space-y-1 pl-5 text-[14px]">{report.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
            </section>
          )}
          <section className="mt-4 rounded-2xl bg-monsoon-soft p-4">
            <h3 className="mb-1.5 font-display text-[16px] font-semibold text-monsoon">{t.disclaimers}</h3>
            <ul className="space-y-1.5 text-[14px]">{report.disclaimers.map((d) => <li key={d}>{d}</li>)}</ul>
          </section>
        </article>
      )}
    </div>
  );
}
