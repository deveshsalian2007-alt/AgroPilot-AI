import type { PolygonGeometry } from "../api/types";
import { LIMITS } from "../config";

const R = 6378137;
const rad = (d: number) => (d * Math.PI) / 180;

/** Geodesic ring area in m² (same spherical formula Leaflet.draw and Turf use). */
export function ringAreaM2(ring: [number, number][]): number {
  if (ring.length < 4) return 0;
  let total = 0;
  for (let i = 0; i < ring.length - 1; i++) {
    const [lon1, lat1] = ring[i];
    const [lon2, lat2] = ring[i + 1];
    total += rad(lon2 - lon1) * (2 + Math.sin(rad(lat1)) + Math.sin(rad(lat2)));
  }
  return Math.abs((total * R * R) / 2);
}

export const areaHa = (g: PolygonGeometry) => ringAreaM2(g.coordinates[0]) / 10_000;

export function centroid(g: PolygonGeometry) {
  const pts = g.coordinates[0].slice(0, -1);
  return {
    lat: pts.reduce((s, p) => s + p[1], 0) / pts.length,
    lon: pts.reduce((s, p) => s + p[0], 0) / pts.length,
  };
}

export function polygonFromLatLngs(latlngs: { lat: number; lng: number }[]): PolygonGeometry {
  const r = (v: number) => Math.round(v * 1e7) / 1e7;
  const ring: [number, number][] = latlngs.map((p) => [r(p.lng), r(p.lat)]);
  const [a, b] = [ring[0], ring[ring.length - 1]];
  if (a[0] !== b[0] || a[1] !== b[1]) ring.push([a[0], a[1]]);
  return { type: "Polygon", coordinates: [ring] };
}

export function sameGeometry(a: PolygonGeometry | null, b: PolygonGeometry | null) {
  return JSON.stringify(a?.coordinates ?? null) === JSON.stringify(b?.coordinates ?? null);
}

/** Stable id from the geometry, so the same field keeps the same field_id. */
export function fieldIdFor(g: PolygonGeometry) {
  const s = JSON.stringify(g.coordinates);
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return `field_${(h >>> 0).toString(36)}`;
}

export type FieldIssue = "TOO_FEW_POINTS" | "TOO_SMALL" | "TOO_LARGE";

// Rough Tamil Nadu box: the MVP targets one Tamil Nadu district (blueprint Section 15).
const TN = { s: 8.0, n: 13.6, w: 76.2, e: 80.4 };

export function checkField(g: PolygonGeometry) {
  const hectares = areaHa(g);
  let error: FieldIssue | null = null;
  if (g.coordinates[0].length < 4) error = "TOO_FEW_POINTS";
  else if (hectares < LIMITS.minHa) error = "TOO_SMALL";
  else if (hectares > LIMITS.maxHa) error = "TOO_LARGE";
  const c = centroid(g);
  const outsideRegion = c.lat < TN.s || c.lat > TN.n || c.lon < TN.w || c.lon > TN.e;
  return { hectares, error, outsideRegion };
}
