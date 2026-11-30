// Raw shapes exchanged with the backend.
//
// Sources of truth (keep in sync):
//   - docs/architecture/API_CONTRACT.md            (draft routes, statuses, error shape)
//   - agents-devesh/schemas/evidence.py            (Evidence, WeatherEvidence, FarmerReport, AgentResult)
//   - geospatial-snehendu/agropilot_geo/engine.py  (evidence + details from analyse_field)
// The UI never reads these directly: src/api/adapter.ts converts them to a ViewModel,
// so a renamed backend field only needs changing in one place.

export type Lang = "en" | "ta";

export interface PolygonGeometry {
  type: "Polygon";
  /** GeoJSON order: [longitude, latitude]; first point repeated at the end. */
  coordinates: [number, number][][];
}

export interface AnalysisInput {
  fieldId: string;
  crop: "paddy";
  language: Lang;
  geometry: PolygonGeometry;
  start: string; // YYYY-MM-DD
  end: string;
}

// ---- Job lifecycle (API_CONTRACT.md) ---------------------------------------

export type JobStatus = "QUEUED" | "PROCESSING" | "COMPLETED" | "PARTIAL" | "FAILED";

export interface CreateJobResponse {
  job_id: string;
  status: JobStatus;
}

export interface JobStatusResponse {
  job_id: string;
  status: JobStatus;
  stage?: string | null;
  updated_at?: string | null;
  error?: ApiErrorBody["error"] | string | null;
}

export interface ApiErrorBody {
  error: { code: string; message: string; details?: string[] };
}

// ---- Evidence (Member 2 -> Member 3) ----------------------------------------

export type ImageryStatus = "USABLE" | "CLOUDY" | "STALE" | "UNAVAILABLE";
export type FloodStatus = "NOT_ANALYSED" | "LOW" | "MODERATE" | "HIGH" | "INCONCLUSIVE";
export type WeatherStatus = "AVAILABLE" | "UNAVAILABLE" | "PARTIAL";
export type Confidence = "HIGH" | "MEDIUM" | "LOW" | "INSUFFICIENT";

export interface NdviObservation {
  date: string;
  mean: number | null;
  median: number | null;
  source_id: string | null;
}

export interface Evidence {
  job_id: string;
  crop: string | null;
  language: Lang;
  imagery_quality: { status: ImageryStatus; valid_pixel_percent: number | null; limitations: string[] };
  ndvi: {
    observations: NdviObservation[];
    change: { absolute: number | null; percent: number | null; method: string | null } | null;
  };
  flood_analysis: { status: FloodStatus; indicator: number | null; method: string | null; limitations: string[] };
  weather: WeatherEvidence;
  provenance: { generated_at: string | null; processing_version: string | null; sources: string[] };
  field_location?: { latitude: number; longitude: number };
  date_range?: { start: string; end: string };
}

export interface WeatherEvidence {
  status: WeatherStatus;
  provider: string | null;
  rainfall_mm: number | null;
  retrieved_at: string | null;
  limitations: string[];
  temperature_c_mean?: number | null;
  humidity_percent_mean?: number | null;
  period_start?: string | null;
  period_end?: string | null;
  forecast_days?: number | null;
  forecast_rainfall_mm?: number | null;
  forecast_temperature_c_mean?: number | null;
  forecast_humidity_percent_mean?: number | null;
}

// ---- Geospatial details (Member 2, not part of the agent evidence) ----------

export interface TimelineEntry {
  date: string;
  scene_id: string;
  status: "USABLE" | "CLOUDY" | "NO_DATA" | "READ_ERROR";
  valid_pixel_percent: number | null;
  cloud_shadow_percent: number | null;
  ndvi_mean: number | null;
  ndvi_median: number | null;
}

export interface LegendStopList {
  type: "continuous";
  stops: [number, string][];
  units?: string;
  masked_colour?: string;
  masked_label?: string;
}
export interface LegendClasses {
  type: "categorical";
  classes: { value: number; colour: string; label: string }[];
}

export interface MapLayerRaw {
  png?: string; // bare file name from the engine
  url?: string; // full URL once the backend uploads to S3 (preferred)
  bounds: [[number, number], [number, number]]; // [[S, W], [N, E]]
  date?: string | null;
  from_date?: string | null;
  to_date?: string | null;
  legend?: LegendStopList | LegendClasses;
}

export interface S1SceneMeta {
  scene_id: string;
  datetime: string;
  orbit_state?: string | null;
  relative_orbit?: number | null;
}

export interface GeoDetails {
  field?: { area_ha: number; centroid: { latitude: number; longitude: number } };
  period?: { start: string; end: string };
  sentinel2?: { scenes_found: number; scenes_usable: number; timeline: TimelineEntry[]; catalogue_error?: string | null };
  vegetation?: {
    vegetation_status: "UNUSUAL_DECLINE" | "STABLE" | "INCREASE" | "INSUFFICIENT_DATA";
    earliest_date: string | null;
    latest_date: string | null;
    previous_date: string | null;
    period_absolute: number | null;
    period_percent: number | null;
    recent_absolute: number | null;
    recent_percent: number | null;
    pixel_decline_fraction: number | null;
    notes: string[];
  };
  flood?: {
    status: FloodStatus;
    indicator: number | null;
    method: string | null;
    affected_area_percent: number | null;
    affected_area_ha: number | null;
    standing_water_fraction: number | null;
    target_scene: S1SceneMeta | null;
    reference_scenes: S1SceneMeta[];
  };
  maps?: Record<string, MapLayerRaw>;
}

// ---- Agent output (Member 3) -------------------------------------------------

export interface Finding {
  indicator: string;
  observation: string;
  interpretation: string;
  observation_date: string | null;
}

export interface FarmerReport {
  language: Lang;
  summary: string;
  findings: Finding[];
  confidence: Confidence;
  limitations: string[];
  generation_mode: "deterministic" | "llm";
  disclaimers: string[];
}

export interface AgentResult {
  job_id: string;
  status: "COMPLETED" | "PARTIAL" | "FAILED";
  report: FarmerReport | null;
  validation_errors: string[];
  validation_warnings: string[];
  sources: string[];
}

// ---- GET /api/results/{job_id} ----------------------------------------------
// Proposed in docs/integration/FRONTEND_INTEGRATION.md: pass module outputs through
// unchanged. Every field is optional so a partial backend still renders.

export interface ResultsResponse {
  job_id: string;
  status: JobStatus;
  stage?: string;
  updated_at?: string;
  evidence?: Evidence;
  details?: GeoDetails;
  weather?: WeatherEvidence;
  /** Report in the requested language (API_CONTRACT.md `report`). */
  report?: FarmerReport | null;
  /** Optional: reports in several languages, keyed by language code. */
  reports?: Partial<Record<Lang, FarmerReport | null>>;
  /** Alternative: the raw AgentResult from run_agent_pipeline(...).to_dict(). */
  agent?: AgentResult;
  sources?: string[];
  validation_warnings?: string[];
  /** Prefix for bare map file names in details.maps[*].png. */
  maps_base_url?: string;
}
