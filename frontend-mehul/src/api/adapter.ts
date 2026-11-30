// The only file that knows backend field names. Everything else uses ViewModel.
import type {
  AnalysisInput, Confidence, FarmerReport, FloodStatus, ImageryStatus, Lang, LegendClasses, LegendStopList,
  ResultsResponse, WeatherEvidence,
} from "./types";

const REQUEST_STYLE = (import.meta.env.VITE_REQUEST_STYLE ?? "contract") as "contract" | "blueprint";
const MAPS_BASE = (import.meta.env.VITE_MAPS_BASE_URL ?? "").trim();

/** Body for POST /api/analyze. Style is switchable until the team locks the contract. */
export function toRequestBody(input: AnalysisInput): Record<string, unknown> {
  const common = { field_id: input.fieldId, crop: input.crop, language: input.language };
  return REQUEST_STYLE === "blueprint"
    ? { ...common, geometry: input.geometry, analysis_period: { start: input.start, end: input.end } }
    : { ...common, field: input.geometry, date_range: { start: input.start, end: input.end } };
}

export type VegetationFlag = "UNUSUAL_DECLINE" | "STABLE" | "INCREASE" | "INSUFFICIENT_DATA";

export interface LayerView {
  id: string;
  url: string;
  bounds: [[number, number], [number, number]];
  date: string | null;
  fromDate: string | null;
  toDate: string | null;
  legend: LegendStopList | LegendClasses | null;
}

export interface PassView {
  date: string;
  state: "clear" | "cloud" | "nodata";
  validPercent: number | null;
  median: number | null;
}

export interface ViewModel {
  jobId: string;
  status: "COMPLETED" | "PARTIAL";
  isSynthetic: boolean;
  period: { start: string | null; end: string | null };
  fieldAreaHa: number | null;
  imagery: { status: ImageryStatus; validPercent: number | null; limitations: string[] };
  ndvi: {
    latest: { date: string; median: number | null; mean: number | null } | null;
    previous: { date: string; median: number | null } | null;
    recentChange: { absolute: number | null; percent: number | null } | null;
    seasonChange: { absolute: number | null; percent: number | null; from: string | null; to: string | null } | null;
    method: string | null;
    flag: VegetationFlag;
    declineShare: number | null;
    notes: string[];
  };
  optical: PassView[];
  radar: { date: string; role: "latest" | "reference" }[];
  flood: {
    status: FloodStatus;
    indicator: number | null;
    percent: number | null;
    hectares: number | null;
    date: string | null;
    method: string | null;
    limitations: string[];
  };
  weather: WeatherEvidence | null;
  layers: LayerView[];
  reports: Partial<Record<Lang, FarmerReport>>;
  confidence: Confidence | null;
  warnings: string[];
  sources: string[];
}

const isAbsolute = (u: string) => /^(https?:|data:|blob:|\/)/.test(u);
const join = (base: string, path: string) => (base ? base.replace(/\/?$/, "/") + path.replace(/^\.?\//, "") : path);

function resolveUrl(raw: { url?: string; png?: string }, respBase?: string): string | null {
  const candidate = raw.url ?? raw.png;
  if (!candidate) return null;
  if (isAbsolute(candidate)) return candidate;
  const base = respBase ?? MAPS_BASE;
  const joined = join(base, candidate);
  if (isAbsolute(joined)) return joined;
  // Relative to where the app is served (used by the bundled demo data).
  return join(import.meta.env.BASE_URL, joined);
}

const SYNTHETIC = /synthetic|mock|fixture|demo data/i;

export function toViewModel(r: ResultsResponse): ViewModel {
  const ev = r.evidence;
  const d = r.details ?? {};
  const obs = [...(ev?.ndvi.observations ?? [])].sort((a, b) => a.date.localeCompare(b.date));
  const last = obs.at(-1) ?? null;
  const veg = d.vegetation;
  const prevObs = veg?.previous_date ? obs.find((o) => o.date === veg.previous_date) : obs.at(-2);

  const reports: Partial<Record<Lang, FarmerReport>> = {};
  for (const [k, v] of Object.entries(r.reports ?? {})) if (v) reports[k as Lang] = v;
  const primary = r.report ?? r.agent?.report ?? null;
  if (primary && !reports[primary.language]) reports[primary.language] = primary;

  const optical: PassView[] = (d.sentinel2?.timeline ?? []).map((t) => ({
    date: t.date,
    state: t.status === "USABLE" ? "clear" : t.status === "CLOUDY" ? "cloud" : "nodata",
    validPercent: t.valid_pixel_percent,
    median: t.ndvi_median,
  }));
  if (!optical.length) optical.push(...obs.map((o) => ({ date: o.date, state: "clear" as const, validPercent: null, median: o.median })));

  const radar: ViewModel["radar"] = [];
  for (const s of d.flood?.reference_scenes ?? []) radar.push({ date: s.datetime.slice(0, 10), role: "reference" });
  if (d.flood?.target_scene) radar.push({ date: d.flood.target_scene.datetime.slice(0, 10), role: "latest" });

  const layers: LayerView[] = [];
  for (const [id, raw] of Object.entries(d.maps ?? {})) {
    const url = resolveUrl(raw, r.maps_base_url);
    if (!url || !raw.bounds) continue;
    layers.push({ id, url, bounds: raw.bounds, date: raw.date ?? null, fromDate: raw.from_date ?? null, toDate: raw.to_date ?? null, legend: raw.legend ?? null });
  }

  const flood = ev?.flood_analysis;
  const indicator = flood?.indicator ?? d.flood?.indicator ?? null;
  const warnings = [...new Set([...(r.validation_warnings ?? []), ...(r.agent?.validation_warnings ?? [])])];
  const sources = [...new Set([...(r.sources ?? []), ...(r.agent?.sources ?? []), ...(ev?.provenance.sources ?? [])])];
  const anyReport = Object.values(reports)[0] ?? null;

  return {
    jobId: r.job_id,
    status: r.status === "PARTIAL" ? "PARTIAL" : "COMPLETED",
    isSynthetic: warnings.some((w) => SYNTHETIC.test(w)) || sources.some((s) => SYNTHETIC.test(s)),
    period: { start: ev?.date_range?.start ?? d.period?.start ?? null, end: ev?.date_range?.end ?? d.period?.end ?? null },
    fieldAreaHa: d.field?.area_ha ?? null,
    imagery: {
      status: ev?.imagery_quality.status ?? "UNAVAILABLE",
      validPercent: ev?.imagery_quality.valid_pixel_percent ?? null,
      limitations: ev?.imagery_quality.limitations ?? [],
    },
    ndvi: {
      latest: last ? { date: last.date, median: last.median, mean: last.mean } : null,
      previous: prevObs && prevObs !== last ? { date: prevObs.date, median: prevObs.median } : null,
      recentChange: veg && veg.recent_absolute !== null ? { absolute: veg.recent_absolute, percent: veg.recent_percent } : null,
      seasonChange: ev?.ndvi.change
        ? { absolute: ev.ndvi.change.absolute, percent: ev.ndvi.change.percent, from: veg?.earliest_date ?? obs[0]?.date ?? null, to: last?.date ?? null }
        : null,
      method: ev?.ndvi.change?.method ?? null,
      flag: veg?.vegetation_status ?? (obs.length >= 2 ? "STABLE" : "INSUFFICIENT_DATA"),
      declineShare: veg?.pixel_decline_fraction ?? null,
      notes: veg?.notes ?? [],
    },
    optical,
    radar,
    flood: {
      status: flood?.status ?? d.flood?.status ?? "NOT_ANALYSED",
      indicator,
      percent: d.flood?.affected_area_percent ?? (indicator !== null ? Math.round(indicator * 1000) / 10 : null),
      hectares: d.flood?.affected_area_ha ?? null,
      date: d.flood?.target_scene?.datetime.slice(0, 10) ?? null,
      method: flood?.method ?? d.flood?.method ?? null,
      limitations: flood?.limitations ?? [],
    },
    weather: r.weather ?? (ev?.weather && ev.weather.status !== "UNAVAILABLE" ? ev.weather : null),
    layers,
    reports,
    confidence: anyReport?.confidence ?? null,
    warnings,
    sources,
  };
}

export type Verdict = "decline" | "water" | "cloudy" | "nodata" | "steady" | "partial";

/** Headline chosen only from measured flags; no new interpretation is added. */
export function verdictOf(v: ViewModel): Verdict {
  if (v.imagery.status === "UNAVAILABLE" && (v.flood.status === "NOT_ANALYSED" || v.flood.status === "INCONCLUSIVE")) return "nodata";
  if (v.ndvi.flag === "UNUSUAL_DECLINE") return "decline";
  if (v.flood.status === "HIGH" || v.flood.status === "MODERATE") return "water";
  if (v.imagery.status === "CLOUDY") return "cloudy";
  if (v.status === "PARTIAL" || v.imagery.status === "STALE") return "partial";
  return "steady";
}
