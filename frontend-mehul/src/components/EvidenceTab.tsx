import type { ReactNode } from "react";
import type { ViewModel } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { fmtDate, fmtNum } from "../lib/format";

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="panel">
      <h3 className="panel-title">{title}</h3>
      <dl className="divide-y divide-silt-200 text-[14px]">{children}</dl>
    </section>
  );
}
const Row = ({ k, v }: { k: string; v: ReactNode }) => (
  <div className="flex justify-between gap-4 py-2">
    <dt className="text-monsoon">{k}</dt>
    <dd className="num text-right font-bold text-ink">{v}</dd>
  </div>
);

export default function EvidenceTab({ v }: { v: ViewModel }) {
  const { t, lang } = useUi();
  const s = t as unknown as Record<string, string>;
  const allLimits = [...new Set([...v.imagery.limitations, ...v.flood.limitations, ...(v.weather?.limitations ?? [])])];

  return (
    <div className="space-y-4" data-testid="evidence">
      <Group title={t.evDates}>
        <Row k={t.evPeriod} v={`${fmtDate(v.period.start, lang)} – ${fmtDate(v.period.end, lang)}`} />
        <Row k={t.evLatest} v={fmtDate(v.ndvi.latest?.date, lang)} />
        <Row k={t.evPrevious} v={fmtDate(v.ndvi.previous?.date, lang)} />
        <Row k={t.evRadar} v={fmtDate(v.flood.date, lang)} />
      </Group>

      <Group title={t.evQuality}>
        <Row k={t.imagery} v={`${s[`img_${v.imagery.status}`]}${v.imagery.validPercent !== null ? ` (${v.imagery.validPercent}% ${t.clearPixels})` : ""}`} />
        <Row k={t.greenness} v={s[`veg_${v.ndvi.flag}`]} />
        <Row k={t.water} v={s[`flood_${v.flood.status}`]} />
        {v.ndvi.declineShare !== null && <Row k={t.evDeclineShare} v={`${fmtNum(v.ndvi.declineShare * 100, 1)}%`} />}
      </Group>

      <Group title={t.evMethods}>
        <Row k={t.evNdviMethod} v={<code className="text-[13px] font-normal">{v.ndvi.method ?? "—"}</code>} />
        <Row k={t.evWaterMethod} v={<code className="text-[13px] font-normal">{v.flood.method ?? "—"}</code>} />
      </Group>

      {allLimits.length > 0 && (
        <section className="panel">
          <h3 className="panel-title">{t.limitations}</h3>
          <ul className="list-disc space-y-1.5 pl-5 text-[14px]">{allLimits.map((l) => <li key={l}>{l}</li>)}</ul>
        </section>
      )}

      <section className="panel">
        <h3 className="panel-title">{t.evSources}</h3>
        {v.sources.length ? (
          <ul className="space-y-1 text-[12.5px]">{v.sources.map((x) => <li key={x}><code className="break-all">{x}</code></li>)}</ul>
        ) : (
          <p className="text-sm text-monsoon">—</p>
        )}
      </section>

      {v.warnings.length > 0 && (
        <section className="panel">
          <h3 className="panel-title">{t.evWarnings}</h3>
          <ul className="list-disc space-y-1 pl-5 text-[13.5px] text-monsoon">{v.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
        </section>
      )}

      <p className="px-1 text-xs text-monsoon">{t.evJob}: <code>{v.jobId}</code></p>
    </div>
  );
}
