import { useEffect, useRef } from "react";
import L from "leaflet";
import "@geoman-io/leaflet-geoman-free";
import { CircleMarker, ImageOverlay, LayersControl, MapContainer, TileLayer, ZoomControl, useMap } from "react-leaflet";
import type { PolygonGeometry } from "../api/types";
import type { LayerView } from "../api/adapter";
import { polygonFromLatLngs } from "../lib/geo";
import { DEFAULT_CENTER, DEFAULT_ZOOM } from "../config";

interface Props {
  field: PolygonGeometry | null;
  onFieldChange: (g: PolygonGeometry | null) => void;
  locked: boolean;
  overlay: LayerView | null;
  opacity: number;
  userLocation: [number, number] | null;
  focus: { bounds?: L.LatLngBoundsExpression; center?: [number, number]; zoom?: number; key: number } | null;
}

const FIELD_STYLE: L.PathOptions = { color: "#F5D547", weight: 3, fillColor: "#F5D547", fillOpacity: 0.06 };

const toLatLngs = (g: PolygonGeometry) => g.coordinates[0].slice(0, -1).map(([lon, lat]) => [lat, lon] as [number, number]);
const toGeometry = (layer: L.Polygon) => polygonFromLatLngs((layer.getLatLngs() as L.LatLng[][])[0]);

/** Geoman draw/edit tools, kept in sync with the `field` state owned by App. */
function FieldEditor({ field, onFieldChange, locked }: Pick<Props, "field" | "onFieldChange" | "locked">) {
  const map = useMap();
  const layerRef = useRef<L.Polygon | null>(null);
  const lastSent = useRef("null");
  const onChange = useRef(onFieldChange);
  onChange.current = onFieldChange;

  const emit = (g: PolygonGeometry | null) => {
    lastSent.current = JSON.stringify(g);
    onChange.current(g);
  };
  const watch = (layer: L.Polygon) => {
    layer.setStyle(FIELD_STYLE);
    const update = () => emit(toGeometry(layer));
    layer.on("pm:edit", update);
    layer.on("pm:dragend", update);
    layer.on("pm:remove", () => {
      if (layerRef.current === layer) layerRef.current = null;
      emit(null);
    });
  };

  useEffect(() => {
    map.pm.setGlobalOptions({
      allowSelfIntersection: false,
      snappable: true,
      pathOptions: FIELD_STYLE,
      templineStyle: { color: "#F5D547" },
      hintlineStyle: { color: "#F5D547", dashArray: [5, 5] },
    });
    const onCreate = (e: { layer: L.Layer }) => {
      const layer = e.layer as L.Polygon;
      if (layerRef.current && layerRef.current !== layer) map.removeLayer(layerRef.current);
      layerRef.current = layer;
      watch(layer);
      emit(toGeometry(layer));
    };
    map.on("pm:create", onCreate as L.LeafletEventHandlerFn);
    return () => void map.off("pm:create", onCreate as L.LeafletEventHandlerFn);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [map]);

  useEffect(() => {
    if (locked) {
      map.pm.disableDraw();
      map.pm.disableGlobalEditMode();
      map.pm.disableGlobalDragMode();
      map.pm.disableGlobalRemovalMode();
      map.pm.removeControls();
      return;
    }
    map.pm.addControls({
      position: "topleft",
      drawMarker: false, drawCircleMarker: false, drawPolyline: false, drawCircle: false, drawText: false,
      drawPolygon: true, drawRectangle: true,
      editMode: true, dragMode: true, removalMode: true, cutPolygon: false, rotateMode: false,
    });
    return () => void map.pm.removeControls();
  }, [map, locked]);

  // Field set from outside (sample field, Clear, restored from storage).
  useEffect(() => {
    const json = JSON.stringify(field);
    if (json === lastSent.current) return;
    lastSent.current = json;
    if (layerRef.current) map.removeLayer(layerRef.current);
    layerRef.current = null;
    if (field) {
      const layer = L.polygon(toLatLngs(field), FIELD_STYLE).addTo(map);
      layerRef.current = layer;
      watch(layer);
      map.fitBounds(layer.getBounds(), { padding: [60, 60], maxZoom: 17 });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [field, map]);

  useEffect(() => void layerRef.current?.bringToFront());
  return null;
}

function MapEffects({ focus }: Pick<Props, "focus">) {
  const map = useMap();
  useEffect(() => {
    const ro = new ResizeObserver(() => map.invalidateSize());
    ro.observe(map.getContainer());
    return () => ro.disconnect();
  }, [map]);
  useEffect(() => {
    if (!focus) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (focus.bounds) map.flyToBounds(focus.bounds, { padding: [70, 70], maxZoom: 17, animate: !reduce, duration: 0.9 });
    else if (focus.center) map.flyTo(focus.center, focus.zoom ?? 17, { animate: !reduce, duration: 0.9 });
  }, [focus, map]);
  return null;
}

export default function FieldMap(p: Props) {
  return (
    <MapContainer center={DEFAULT_CENTER} zoom={DEFAULT_ZOOM} zoomControl={false} className="h-full w-full">
      <LayersControl position="topright">
        <LayersControl.BaseLayer checked name="Satellite photo">
          <TileLayer
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            attribution="Imagery &copy; Esri, Maxar, Earthstar Geographics"
            maxZoom={19}
          />
        </LayersControl.BaseLayer>
        <LayersControl.BaseLayer name="Street map">
          <TileLayer
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            maxZoom={19}
          />
        </LayersControl.BaseLayer>
      </LayersControl>
      {p.overlay && (
        <ImageOverlay key={p.overlay.url} url={p.overlay.url} bounds={p.overlay.bounds} opacity={p.opacity} className="raster reveal" />
      )}
      {p.userLocation && (
        <CircleMarker center={p.userLocation} radius={7} pathOptions={{ color: "#fff", weight: 2, fillColor: "#2166AC", fillOpacity: 1 }} />
      )}
      <ZoomControl position="bottomright" />
      <FieldEditor field={p.field} onFieldChange={p.onFieldChange} locked={p.locked} />
      <MapEffects focus={p.focus} />
    </MapContainer>
  );
}
