import type { ViewModel } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { daysBetween, fmtShort } from "../lib/format";

/**
 * The signature element: every satellite pass over the field on one time axis.
 * Optical passes are clear or hidden by cloud; radar passes see through cloud.
 */
export default function SatelliteVisits({ v }: { v: ViewModel }) {
  const { t, lang } = useUi();
  const dates = [...v.optical.map((o) => o.date), ...v.radar.map((r) => r.date)].sort();
  const start = v.period.start ?? dates[0];
  const end = v.period.end ?? dates.at(-1);
  if (!start || !end || (!v.optical.length && !v.radar.length)) {
    return (
      <section className="panel">
        <h3 className="panel-title">{t.visitsTitle}</h3>
        <p className="text-sm text-monsoon">{t.visitsNone}</p>
      </section>
    );
  }
  const span = Math.max(1, daysBetween(start, end));
  const pos = (d: string) => `${Math.min(100, Math.max(0, (daysBetween(start, d) / span) * 100))}%`;
  const clear = v.optical.filter((o) => o.state === "clear").length;
  const latestClear = [...v.optical].reverse().find((o) => o.state === "clear")?.date;

  // Month ticks along the axis
  const ticks: string[] = [];
  const d0 = new Date(start + "T00:00:00");
  for (let m = new Date(d0.getFullYear(), d0.getMonth() + 1, 1); m.toLocaleDateString("en-CA") <= end; m = new Date(m.getFullYear(), m.getMonth() + 1, 1))
    ticks.push(m.toLocaleDateString("en-CA"));

  return (
    <section className="panel" data-testid="visits">
      <h3 className="panel-title mb-1">{t.visitsTitle}</h3>
      <p className="mb-4 text-sm text-monsoon">{t.visitsSummary(clear, v.optical.length)}</p>

      <div className="grid grid-cols-[6.5rem_1fr] items-center gap-x-3 gap-y-3 text-[12.5px]">
        <span className="font-bold text-paddy-900">{t.visitsOptical}</span>
        <div className="relative h-7 rounded-md bg-silt">
          {v.optical.map((o) => (
            <span
              key={o.date}
              title={`${fmtShort(o.date, lang)}: ${o.state === "clear" ? t.visitClear : t.visitCloud}${o.validPercent !== null ? ` (${o.validPercent}% ${t.clearPixels})` : ""}`}
              className={`absolute top-1 h-5 w-[7px] -translate-x-1/2 rounded-[3px] ${o.state === "clear" ? "bg-sprout" : "hatch ring-1 ring-silt-300"} ${o.date === latestClear ? "ring-2 ring-paddy-900" : ""}`}
              style={{ left: pos(o.date) }}
            />
          ))}
        </div>

        <span className="font-bold text-paddy-900">{t.visitsRadar}</span>
        <div className="relative h-7 rounded-md bg-silt">
          {v.radar.map((r) => (
            <span
              key={r.date}
              title={`${fmtShort(r.date, lang)}: ${r.role === "latest" ? t.visitRadarLatest : t.visitRadar}`}
              className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rotate-45 rounded-[2px] ${r.role === "latest" ? "bg-water ring-2 ring-paddy-900" : "bg-water/55"}`}
              style={{ left: pos(r.date) }}
            />
          ))}
        </div>

        <span />
        <div className="relative h-4 text-[11.5px] text-monsoon">
          {ticks.map((m) => (
            <span key={m} className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: pos(m) }}>
              {new Date(m + "T00:00:00").toLocaleDateString(lang === "ta" ? "ta-IN" : "en-IN", { month: "short" })}
            </span>
          ))}
        </div>
      </div>

      <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1.5 text-[12.5px] text-monsoon">
        <span className="flex items-center gap-1.5"><span className="h-3.5 w-[7px] rounded-[2px] bg-sprout" /> {t.visitClear}</span>
        <span className="flex items-center gap-1.5"><span className="hatch h-3.5 w-[7px] rounded-[2px] ring-1 ring-silt-300" /> {t.visitCloud}</span>
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rotate-45 rounded-[2px] bg-water" /> {t.visitRadar}</span>
      </div>
    </section>
  );
}
