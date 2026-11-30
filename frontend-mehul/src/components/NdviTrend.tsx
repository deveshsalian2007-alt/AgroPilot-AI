import { CartesianGrid, ComposedChart, Line, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis } from "recharts";
import type { ViewModel } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { fmtNum, fmtShort } from "../lib/format";

interface Row { date: string; median: number | null; cloud: number | null; valid: number | null }

export default function NdviTrend({ v }: { v: ViewModel }) {
  const { t, lang } = useUi();
  const rows: Row[] = v.optical.map((o) => ({
    date: o.date,
    median: o.state === "clear" ? o.median : null,
    cloud: o.state === "clear" ? null : 0.03,
    valid: o.validPercent,
  }));
  const hasData = rows.some((r) => r.median !== null);

  return (
    <section className="panel">
      <h3 className="panel-title mb-1">{t.trendTitle}</h3>
      <p className="mb-2 text-sm text-monsoon">{t.greennessHint}</p>
      {hasData ? (
        <div className="h-56" data-testid="ndvi-chart">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={rows} margin={{ top: 8, right: 8, left: -22, bottom: 0 }}>
              <CartesianGrid stroke="#e3e8d8" vertical={false} />
              <XAxis dataKey="date" tickFormatter={(d) => fmtShort(String(d), lang)} tick={{ fontSize: 11.5, fill: "#3e5560" }} minTickGap={28} tickLine={false} axisLine={{ stroke: "#cfd6c1" }} />
              <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fontSize: 11.5, fill: "#3e5560" }} tickLine={false} axisLine={false} />
              <Tooltip
                cursor={{ stroke: "#8dbf4a", strokeWidth: 1 }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const r = payload[0].payload as Row;
                  return (
                    <div className="rounded-lg bg-paddy-950 px-3 py-2 text-[12.5px] text-white shadow-lg">
                      <div className="font-bold">{fmtShort(r.date, lang)}</div>
                      {r.median !== null ? <div className="num">NDVI {fmtNum(r.median, 3)}</div> : <div>{t.trendCloud}</div>}
                      {r.valid !== null && <div className="num opacity-75">{r.valid}% {t.clearPixels}</div>}
                    </div>
                  );
                }}
              />
              <Line type="monotone" dataKey="median" stroke="#1f4d2b" strokeWidth={2.5} connectNulls dot={{ r: 3, fill: "#8dbf4a", stroke: "#1f4d2b", strokeWidth: 1.5 }} activeDot={{ r: 5 }} isAnimationActive={false} />
              <Scatter dataKey="cloud" fill="#9aa596" shape="square" isAnimationActive={false} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <p className="text-sm text-monsoon">{t.trendEmpty}</p>
      )}
      {hasData && rows.some((r) => r.cloud !== null) && (
        <p className="mt-1 flex items-center gap-1.5 text-[12.5px] text-monsoon">
          <span className="inline-block h-2.5 w-2.5 bg-[#9aa596]" /> {t.trendCloud}
        </p>
      )}
    </section>
  );
}
