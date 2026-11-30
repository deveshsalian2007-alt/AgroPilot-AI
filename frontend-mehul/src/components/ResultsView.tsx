import { useState, type ReactNode } from "react";
import { CloudOff, CloudRain, Droplets, FlaskConical, Leaf, SatelliteDish, TrendingDown } from "lucide-react";
import type { Lang } from "../api/types";
import { verdictOf, type Verdict, type ViewModel } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { fmtDate, fmtNum, fmtShort, fmtSigned } from "../lib/format";
import SatelliteVisits from "./SatelliteVisits";
import NdviTrend from "./NdviTrend";
import ReportTab from "./ReportTab";
import EvidenceTab from "./EvidenceTab";

const VERDICT: Record<Verdict, { icon: typeof Leaf; bar: string; tint: string }> = {
  decline: { icon: TrendingDown, bar: "bg-decline", tint: "text-decline" },
  water: { icon: Droplets, bar: "bg-water", tint: "text-water" },
  cloudy: { icon: CloudOff, bar: "bg-monsoon", tint: "text-monsoon" },
  nodata: { icon: SatelliteDish, bar: "bg-monsoon", tint: "text-monsoon" },
  partial: { icon: CloudOff, bar: "bg-turmeric", tint: "text-turmeric" },
  steady: { icon: Leaf, bar: "bg-sprout", tint: "text-paddy-700" },
};
const CONF_LEVELS = ["INSUFFICIENT", "LOW", "MEDIUM", "HIGH"] as const;

function ConfidenceMeter({ value }: { value: ViewModel["confidence"] }) {
  const { t } = useUi();
  const n = value ? CONF_LEVELS.indexOf(value) : -1;
  const colour = n >= 3 ? "bg-paddy-700" : n === 2 ? "bg-sprout" : n === 1 ? "bg-turmeric" : "bg-decline";
  return (
    <div className="flex items-center gap-3" data-testid="confidence">
      <div className="flex gap-1" aria-hidden>
        {[0, 1, 2, 3].map((i) => <span key={i} className={`h-2.5 w-6 rounded-full ${i <= n ? colour : "bg-silt-200"}`} />)}
      </div>
      <span className="text-sm">
        {t.confidence}: <strong>{value ? (t as unknown as Record<string, string>)[`conf_${value}`] : "—"}</strong>
      </span>
    </div>
  );
}

function Tile({ icon, label, value, sub, tone = "ink" }: { icon: ReactNode; label: string; value: string; sub?: string; tone?: "ink" | "decline" | "water" | "good" }) {
  const c = { ink: "text-paddy-950", decline: "text-decline", water: "text-water", good: "text-paddy-700" }[tone];
  return (
    <div className="rounded-2xl bg-white p-3.5 ring-1 ring-silt-200">
      <div className="flex items-center gap-1.5 text-[12.5px] font-bold text-monsoon">{icon}{label}</div>
      <div className={`num mt-1 font-display text-[26px] font-bold leading-none ${c}`}>{value}</div>
      {sub && <div className="mt-1.5 text-[12px] leading-snug text-monsoon">{sub}</div>}
    </div>
  );
}

function Weather({ v }: { v: ViewModel }) {
  const { t, lang } = useUi();
  const w = v.weather;
  if (!w) return (
    <section className="panel"><h3 className="panel-title">{t.weatherTitle}</h3><p className="text-sm text-monsoon">{t.weatherNone}</p></section>
  );
  const col = (title: string, rain?: number | null, temp?: number | null, hum?: number | null, sub?: string) => (
    <div>
      <div className="mb-1 text-sm font-bold text-paddy-900">{title}</div>
      {sub && <div className="mb-2 text-[12px] text-monsoon">{sub}</div>}
      <dl className="space-y-1 text-[14px]">
        <div className="flex justify-between gap-3"><dt className="text-monsoon">{t.weatherRain}</dt><dd className="num font-bold">{rain == null ? "—" : `${fmtNum(rain, 1)} mm`}</dd></div>
        <div className="flex justify-between gap-3"><dt className="text-monsoon">{t.weatherTemp}</dt><dd className="num font-bold">{temp == null ? "—" : `${fmtNum(temp, 1)} °C`}</dd></div>
        <div className="flex justify-between gap-3"><dt className="text-monsoon">{t.weatherHumidity}</dt><dd className="num font-bold">{hum == null ? "—" : `${fmtNum(hum, 0)}%`}</dd></div>
      </dl>
    </div>
  );
  return (
    <section className="panel">
      <h3 className="panel-title">{t.weatherTitle}</h3>
      <div className="grid gap-4 sm:grid-cols-2">
        {col(t.weatherPast, w.rainfall_mm, w.temperature_c_mean, w.humidity_percent_mean,
          w.period_start ? `${fmtShort(w.period_start, lang)} – ${fmtShort(w.period_end, lang)}` : undefined)}
        {w.forecast_days ? col(t.weatherNext, w.forecast_rainfall_mm, w.forecast_temperature_c_mean, w.forecast_humidity_percent_mean, `${w.forecast_days} ${t.days}`) : null}
      </div>
      {w.provider && <p className="mt-3 text-[12px] text-monsoon">{w.provider}</p>}
    </section>
  );
}

function Overview({ v }: { v: ViewModel }) {
  const { t, lang } = useUi();
  const n = v.ndvi;
  const recent = n.recentChange;
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2.5">
        <Tile icon={<Leaf size={14} aria-hidden />} label={t.greenness} value={n.latest ? fmtNum(n.latest.median) : t.notAvailable}
          sub={n.latest ? `${t.on} ${fmtDate(n.latest.date, lang)}`.trim() : undefined} />
        <Tile icon={<TrendingDown size={14} aria-hidden />} label={t.recentChange}
          value={recent ? fmtSigned(recent.absolute, 2) : t.notAvailable}
          sub={recent && n.previous ? `${recent.percent !== null ? fmtSigned(recent.percent, 1, "%") + ", " : ""}${fmtShort(n.previous.date, lang)} – ${fmtShort(n.latest?.date, lang)}` : undefined}
          tone={n.flag === "UNUSUAL_DECLINE" ? "decline" : "ink"} />
        <Tile icon={<Droplets size={14} aria-hidden />} label={t.water}
          value={v.flood.percent !== null ? `${fmtNum(v.flood.percent, 1)}%` : t.notAvailable}
          sub={v.flood.percent !== null ? `${t.ofField}${v.flood.hectares !== null ? `, ${fmtNum(v.flood.hectares, 2)} ${t.ha}` : ""}${v.flood.date ? `, ${fmtShort(v.flood.date, lang)}` : ""}` : undefined}
          tone={v.flood.status === "HIGH" || v.flood.status === "MODERATE" ? "water" : "ink"} />
        <Tile icon={<CloudRain size={14} aria-hidden />} label={t.rain}
          value={v.weather?.rainfall_mm != null ? `${fmtNum(v.weather.rainfall_mm, 1)} mm` : t.notAvailable} />
      </div>
      {n.seasonChange && (
        <p className="px-1 text-[13px] text-monsoon">
          {t.seasonChange}: <strong className="num text-ink">{fmtSigned(n.seasonChange.absolute, 2)}</strong>
          {n.seasonChange.percent !== null && <span className="num"> ({fmtSigned(n.seasonChange.percent, 1, "%")})</span>}
          {n.seasonChange.from && <span>, {fmtShort(n.seasonChange.from, lang)} – {fmtShort(n.seasonChange.to, lang)}</span>}
        </p>
      )}
      <SatelliteVisits v={v} />
      <NdviTrend v={v} />
      <Weather v={v} />
      <p className="px-1 text-[12.5px] text-monsoon">{t.disclaimer}</p>
    </div>
  );
}

type Tab = "overview" | "report" | "evidence";

export default function ResultsView({ v, reportLang, onNew, layerSlot }: { v: ViewModel; reportLang: Lang; onNew: () => void; layerSlot?: ReactNode }) {
  const { t } = useUi();
  const [tab, setTab] = useState<Tab>("overview");
  const verdict = verdictOf(v);
  const V = VERDICT[verdict];
  const tabs: [Tab, string][] = [["overview", t.tabOverview], ["report", t.tabReport], ["evidence", t.tabEvidence]];

  return (
    <div className="space-y-4" data-testid="results">
      {v.isSynthetic && (
        <div className="flex items-start gap-2 rounded-xl bg-turmeric-soft px-3 py-2.5 text-[13px] text-ink" role="note">
          <FlaskConical size={16} className="mt-0.5 shrink-0 text-turmeric" aria-hidden /> {t.syntheticBanner}
        </div>
      )}

      <header className="relative overflow-hidden rounded-2xl bg-white p-5 pl-6 ring-1 ring-silt-200">
        <span className={`absolute inset-y-0 left-0 w-1.5 ${V.bar}`} aria-hidden />
        <V.icon size={26} className={V.tint} aria-hidden />
        <h2 className="mt-2 text-[25px] font-bold leading-[1.15] text-paddy-950" data-testid="verdict">
          {(t as unknown as Record<string, string>)[`verdict_${verdict}`]}
        </h2>
        <p className="mt-1.5 text-sm text-monsoon">{t.verdictNote}</p>
        <div className="mt-4"><ConfidenceMeter value={v.confidence} /></div>
      </header>

      {layerSlot}

      <div className="no-print sticky top-0 z-10 -mx-1 flex items-center justify-between gap-2 bg-silt/95 px-1 py-1 backdrop-blur" role="tablist">
        <div className="flex gap-1">
          {tabs.map(([id, label]) => (
            <button key={id} type="button" role="tab" aria-selected={tab === id} onClick={() => setTab(id)} data-testid={`tab-${id}`}
              className={`rounded-lg px-2.5 py-2 text-[14px] font-bold transition-colors sm:px-3 sm:text-[15px] ${tab === id ? "bg-paddy-800 text-white" : "text-paddy-900 hover:bg-white"}`}>
              {label}
            </button>
          ))}
        </div>
        <button type="button" className="btn-text whitespace-nowrap" onClick={onNew}>{t.newAnalysis}</button>
      </div>

      <div role="tabpanel">
        {tab === "overview" && <Overview v={v} />}
        {tab === "report" && <ReportTab v={v} preferred={reportLang} />}
        {tab === "evidence" && <EvidenceTab v={v} />}
      </div>
    </div>
  );
}
