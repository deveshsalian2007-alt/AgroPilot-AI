import type { LayerView } from "../api/adapter";
import { useUi } from "../lib/i18n";
import { fmtShort } from "../lib/format";

const ORDER = ["ndvi_latest", "ndvi_change", "surface_water"];

function Gradient({ stops }: { stops: [number, string][] }) {
  const min = stops[0][0];
  const max = stops[stops.length - 1][0];
  const css = stops.map(([v, c]) => `${c} ${(((v - min) / (max - min)) * 100).toFixed(1)}%`).join(", ");
  return <div className="h-2.5 w-full rounded-full" style={{ background: `linear-gradient(90deg, ${css})` }} />;
}

/** Floating map card: pick one layer, read its legend (built from Member 2's manifest), set strength. */
export default function MapLayerCard({ layers, active, onActive, opacity, onOpacity }: {
  layers: LayerView[];
  active: string | null;
  onActive: (id: string | null) => void;
  opacity: number;
  onOpacity: (v: number) => void;
}) {
  const { t, lang } = useUi();
  const sorted = [...layers].sort((a, b) => ORDER.indexOf(a.id) - ORDER.indexOf(b.id));
  const layer = sorted.find((l) => l.id === active) ?? null;
  const label = (id: string) => (t as unknown as Record<string, string>)[`layer_${id}`] ?? id.replace(/_/g, " ");
  const legend = layer?.legend;

  return (
    <div className="no-print w-[17.5rem] rounded-2xl bg-white/95 p-3 shadow-[0_6px_24px_rgb(16_42_24/0.25)] backdrop-blur" role="group" aria-label={t.mapView}>
      <div className="mb-2 text-sm font-bold text-paddy-950">{t.mapView}</div>
      <div className="grid grid-cols-2 gap-1 rounded-xl bg-silt p-1 text-[13px]">
        {[null, ...sorted.map((l) => l.id)].map((id) => (
          <button
            key={id ?? "none"}
            type="button"
            aria-pressed={active === id}
            onClick={() => onActive(id)}
            className={`rounded-lg px-2 py-1.5 font-bold transition-colors ${active === id ? "bg-paddy-800 text-white" : "text-paddy-900 hover:bg-white"}`}
          >
            {id ? label(id) : t.layer_none}
          </button>
        ))}
      </div>

      {layer && legend && (
        <div className="mt-3 space-y-1.5 text-[12.5px] text-monsoon">
          {legend.type === "continuous" ? (
            <>
              <Gradient stops={legend.stops} />
              <div className="flex justify-between">
                <span>{layer.id === "ndvi_change" ? t.legendLoss : t.legendLow}</span>
                <span>{layer.id === "ndvi_change" ? t.legendGain : t.legendHigh}</span>
              </div>
              {legend.masked_colour && (
                <div className="flex items-center gap-2">
                  <span className="inline-block h-3 w-3 rounded-sm" style={{ background: legend.masked_colour }} /> {t.legendMasked}
                </div>
              )}
            </>
          ) : (
            legend.classes.map((c) => (
              <div key={c.value} className="flex items-center gap-2">
                <span className="inline-block h-3 w-3 shrink-0 rounded-sm" style={{ background: c.colour }} />
                <span>{c.label}</span>
              </div>
            ))
          )}
          <div className="pt-0.5 text-paddy-900">
            {layer.fromDate && layer.toDate
              ? `${t.layerFrom} ${fmtShort(layer.fromDate, lang)} – ${fmtShort(layer.toDate, lang)}`
              : layer.date
                ? `${t.layerDate}: ${fmtShort(layer.date, lang)}`
                : null}
          </div>
          <label className="block pt-1">
            <span className="sr-only">{t.opacity}</span>
            <input type="range" min={0.25} max={1} step={0.05} value={opacity} onChange={(e) => onOpacity(Number(e.target.value))} className="w-full accent-paddy-800" aria-label={t.opacity} />
          </label>
        </div>
      )}
    </div>
  );
}
