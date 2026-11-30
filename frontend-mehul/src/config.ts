import type { PolygonGeometry } from "./api/types";

// Demo area proposed by Member 2 (DECISIONS.md D-004): Cauvery delta near Needamangalam.
// SAMPLE_FIELD is geospatial-snehendu/examples/sample_request.json. Member 2 still has to
// confirm on imagery that it is a paddy plot; update both files together if it changes.
export const SAMPLE_FIELD: PolygonGeometry = {
  type: "Polygon",
  coordinates: [[
    [79.42, 10.78], [79.4215, 10.78], [79.4215, 10.7813], [79.42, 10.7813], [79.42, 10.78],
  ]],
};
export const DEFAULT_CENTER: [number, number] = [10.7806, 79.4207];
export const DEFAULT_ZOOM = 15;

// Same limits as geospatial-snehendu/agropilot_geo/config.py and engine.py, so the
// browser catches mistakes before a job is created. The backend still validates.
export const LIMITS = {
  minHa: 0.05,
  maxHa: 500,
  maxPeriodDays: 400,
  earliestStart: "2017-03-28", // Sentinel-2 L2A coverage
};

/** Default window: roughly one samba paddy season ending today. */
export const DEFAULT_PERIOD_DAYS = 118;
