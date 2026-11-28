import { useCallback, useEffect, useMemo, useState } from "react";
import type { LatLngBoundsExpression } from "leaflet";
import AppHeader from "./components/AppHeader";
import FieldMap from "./components/FieldMap";
import MapLayerCard from "./components/MapLayerCard";
import PlanPanel from "./components/PlanPanel";
import ResultsView from "./components/ResultsView";
import { JobFailed, JobProgress } from "./components/JobStates";
import { api, USE_MOCK } from "./api/client";
import { getScenario, setScenario as setMockScenario, type Scenario } from "./api/mock";
import { verdictOf } from "./api/adapter";
import type { AnalysisInput, Lang, PolygonGeometry } from "./api/types";
import { useAnalysisJob } from "./hooks/useAnalysisJob";
import { checkField, fieldIdFor } from "./lib/geo";
import { STRINGS, UiContext } from "./lib/i18n";
import { daysAgoISO, daysBetween, todayISO } from "./lib/format";
import { DEFAULT_PERIOD_DAYS, LIMITS, SAMPLE_FIELD } from "./config";

// Browser storage can be unavailable (private mode, some embeds): never let it break the app.
const store = {
  get<T>(key: string, fallback: T): T {
    try {
      const raw = localStorage.getItem(key);
      return raw ? (JSON.parse(raw) as T) : fallback;
    } catch {
      return fallback;
    }
  },
  set(key: string, value: unknown) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* ignore */
    }
  },
};

type Focus = { bounds?: LatLngBoundsExpression; center?: [number, number]; zoom?: number; key: number } | null;

export default function App() {
  const today = todayISO();
  const [uiLang, setUiLang] = useState<Lang>(() => store.get<Lang>("agropilot.uiLang", "en"));
  const [reportLang, setReportLang] = useState<Lang>(() => store.get<Lang>("agropilot.reportLang", "ta"));
  const [field, setField] = useState<PolygonGeometry | null>(() => store.get<PolygonGeometry | null>("agropilot.field", null));
  const [period, setPeriod] = useState({ start: daysAgoISO(DEFAULT_PERIOD_DAYS), end: today });
  const [scenario, setScenario] = useState<Scenario>(getScenario());
  const [activeLayer, setActiveLayer] = useState<string | null>(null);
  const [opacity, setOpacity] = useState(0.85);
  const [userLocation, setUserLocation] = useState<[number, number] | null>(null);
  const [focus, setFocus] = useState<Focus>(null);
  const [serverUp, setServerUp] = useState<boolean | null>(null);
  const [lastInput, setLastInput] = useState<AnalysisInput | null>(null);
  const { phase, start, reset } = useAnalysisJob();

  const t = STRINGS[uiLang];
  const setLang = (l: Lang) => {
    setUiLang(l);
    store.set("agropilot.uiLang", l);
  };
  useEffect(() => void (document.documentElement.lang = uiLang), [uiLang]);

  useEffect(() => {
    if (USE_MOCK) return;
    api.health().then(() => setServerUp(true)).catch(() => setServerUp(false));
  }, []);

  const onFieldChange = useCallback((g: PolygonGeometry | null) => {
    setField(g);
    store.set("agropilot.field", g);
  }, []);

  const check = useMemo(() => (field ? checkField(field) : { hectares: 0, error: null, outsideRegion: false }), [field]);
  const periodOk = useMemo(() => {
    const { start: s, end: e } = period;
    return !!s && !!e && s < e && e <= today && s >= LIMITS.earliestStart && daysBetween(s, e) <= LIMITS.maxPeriodDays;
  }, [period, today]);

  const view = phase.kind === "done" ? phase.view : null;

  // When results arrive: pick the layer that matches the headline and frame it.
  useEffect(() => {
    if (!view) return setActiveLayer(null);
    const ids = view.layers.map((l) => l.id);
    const verdict = verdictOf(view);
    const pick =
      (verdict === "decline" && ids.includes("ndvi_change") && "ndvi_change") ||
      (verdict === "water" && ids.includes("surface_water") && "surface_water") ||
      (ids.includes("ndvi_latest") && "ndvi_latest") ||
      ids[0] ||
      null;
    setActiveLayer(pick);
    const b = view.layers[0]?.bounds;
    if (b) setFocus({ bounds: b, key: Date.now() });
  }, [view]);

  const analyse = () => {
    if (!field) return;
    const input: AnalysisInput = { fieldId: fieldIdFor(field), crop: "paddy", language: reportLang, geometry: field, start: period.start, end: period.end };
    setLastInput(input);
    start(input);
  };

  const locate = () => {
    navigator.geolocation?.getCurrentPosition(
      (pos) => {
        const c: [number, number] = [pos.coords.latitude, pos.coords.longitude];
        setUserLocation(c);
        setFocus({ center: c, zoom: 17, key: Date.now() });
      },
      () => {},
      { enableHighAccuracy: true, timeout: 10_000 },
    );
  };

  const overlay = view?.layers.find((l) => l.id === activeLayer) ?? null;
  const busy = phase.kind === "running";

  return (
    <UiContext.Provider value={{ lang: uiLang, t, setLang }}>
      <div className="flex h-full flex-col">
        <AppHeader isMock={USE_MOCK} serverUp={serverUp} />
        <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
          <div className="no-print relative h-[46vh] shrink-0 lg:order-2 lg:h-auto lg:flex-1">
            <FieldMap
              field={field}
              onFieldChange={onFieldChange}
              locked={busy || !!view}
              overlay={overlay}
              opacity={opacity}
              userLocation={userLocation}
              focus={focus}
            />
            {view && view.layers.length > 0 && (
              <div className="absolute bottom-3 left-3 z-[500] hidden lg:block">
                <MapLayerCard layers={view.layers} active={activeLayer} onActive={setActiveLayer} opacity={opacity} onOpacity={setOpacity} />
              </div>
            )}
          </div>

          <aside className="print-full min-h-0 flex-1 overflow-y-auto bg-silt px-4 py-5 lg:order-1 lg:w-[470px] lg:flex-none lg:border-r lg:border-silt-200 lg:px-6 lg:py-6">
            {phase.kind === "running" ? (
              <JobProgress stage={phase.stage} startedAt={phase.startedAt} onCancel={reset} />
            ) : phase.kind === "failed" ? (
              <JobFailed code={phase.code} message={phase.message} details={phase.details}
                onRetry={() => lastInput && start(lastInput)} onEdit={reset} />
            ) : view ? (
              <ResultsView
                v={view}
                reportLang={reportLang}
                onNew={reset}
                layerSlot={view.layers.length > 0 ? (
                  <div className="lg:hidden [&>div]:w-full [&>div]:shadow-none [&>div]:ring-1 [&>div]:ring-silt-200">
                    <MapLayerCard layers={view.layers} active={activeLayer} onActive={setActiveLayer} opacity={opacity} onOpacity={setOpacity} />
                  </div>
                ) : null}
              />
            ) : (
              <PlanPanel
                field={field}
                hectares={check.hectares}
                fieldError={check.error}
                outsideRegion={check.outsideRegion}
                period={period}
                periodOk={periodOk}
                onPeriod={setPeriod}
                reportLang={reportLang}
                onReportLang={(l) => {
                  setReportLang(l);
                  store.set("agropilot.reportLang", l);
                }}
                onSample={() => {
                  onFieldChange(JSON.parse(JSON.stringify(SAMPLE_FIELD)));
                  setFocus({ center: [10.7806, 79.4207], zoom: 17, key: Date.now() });
                }}
                onLocate={locate}
                onClear={() => onFieldChange(null)}
                onAnalyse={analyse}
                isMock={USE_MOCK}
                scenario={scenario}
                onScenario={(s) => {
                  setScenario(s);
                  setMockScenario(s);
                }}
                today={today}
              />
            )}
          </aside>
        </main>
      </div>
    </UiContext.Provider>
  );
}
