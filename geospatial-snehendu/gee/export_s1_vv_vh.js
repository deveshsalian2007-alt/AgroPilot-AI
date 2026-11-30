// =============================================================================
// AgroPilot AI: export real Sentinel-1 VV + VH Sigma0 (dB) for one field
// Run at https://code.earthengine.google.com (paste, then click "Run").
// Output goes to your Google Drive folder AgroPilot_S1. No keys or code installs.
//
// Dataset: COPERNICUS/S1_GRD. Earth Engine has already applied, in order: orbit
// file, GRD border-noise removal, thermal-noise removal, radiometric calibration
// to sigma0, terrain correction (orthorectification with the SRTM 30 m DEM;
// ASTER DEM above 60 deg latitude), and conversion to dB (10*log10).
// Do NOT apply log10 again. No speckle filter and no radiometric terrain
// flattening (gamma0) are applied.
//
// SAFEGUARD: export tasks are created only when FIELD_VERIFIED is true. Run once
// with it false, check the yellow field outline on the satellite basemap, then
// set it to true and Run again.
// =============================================================================

// ---- 1. Inputs (edit these if you change the field or dates) ----------------
// Set to true ONLY after checking on the satellite basemap that the yellow
// outline lies entirely inside one real crop field (no road, building, river,
// canal or neighbouring plot). Change it back to false whenever `field` changes.
var FIELD_VERIFIED = false;
var FIELD_ID = 'demo_field_cauvery_delta_01';
var field = ee.Geometry.Polygon([[
  [79.4200, 10.7800], [79.4215, 10.7800], [79.4215, 10.7813],
  [79.4200, 10.7813], [79.4200, 10.7800]
]]);
var START = '2026-08-01';
var END = '2026-11-30';          // exclusive: up to and including 29 Nov
var CRS = 'EPSG:32644';          // UTM zone 44N (Cauvery delta)
var CHIP_PX = 256;               // 256 px x 10 m = 2.56 km square around the field
var MIN_GAP_DAYS = 11;           // previous image must be at least this much earlier
var DRIVE_FOLDER = 'AgroPilot_S1';
var NODATA = -9999;              // written where Earth Engine has no data

// ---- 2. A 10 m grid snapped to whole metres in UTM, centred on the field ----
var proj = ee.Projection(CRS);
var c = field.centroid(1).transform(proj, 1).coordinates();
var half = CHIP_PX * 10 / 2;
var x0 = ee.Number(c.get(0)).subtract(half).divide(10).floor().multiply(10).getInfo();
var y0 = ee.Number(c.get(1)).add(half).divide(10).ceil().multiply(10).getInfo();
var region = ee.Geometry.Rectangle([x0, y0 - CHIP_PX * 10, x0 + CHIP_PX * 10, y0], proj, false);
var crsTransform = [10, 0, x0, 0, -10, y0];   // identical for every export -> same pixel grid

// ---- 3. Find Sentinel-1 scenes (IW, 10 m, both VV and VH) -------------------
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(region)
  .filterDate(START, END)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .filter(ee.Filter.eq('resolution_meters', 10))
  .map(function (img) {
    return img.set({
      date: img.date().format('YYYY-MM-dd HH:mm'),
      covers_chip: img.geometry().contains(region, 1)
    });
  });

print('Sentinel-1 scenes found:', s1.size());
print('Scenes [product, date (UTC), pass, relative orbit, platform, covers whole chip]:',
  s1.sort('system:time_start').reduceColumns(ee.Reducer.toList(6),
    ['system:index', 'date', 'orbitProperties_pass', 'relativeOrbitNumber_start',
     'platform_number', 'covers_chip']).get('list'));

// ---- 4. Choose: latest scene that covers the whole chip, then the most recent
//         earlier scene from the SAME pass + relative orbit (comparable geometry)
var covering = s1.filter(ee.Filter.eq('covers_chip', true)).sort('system:time_start', false);
var nCovering = covering.size().getInfo();
if (nCovering === 0) {
  print('STOP: no single scene covers the whole chip. Widen the dates or reduce CHIP_PX. ' +
        '(Same-date slices could be mosaicked, but that is not done automatically here.)');
} else {
  var latest = ee.Image(covering.first());
  var previousCands = covering
    .filter(ee.Filter.eq('orbitProperties_pass', latest.get('orbitProperties_pass')))
    .filter(ee.Filter.eq('relativeOrbitNumber_start', latest.get('relativeOrbitNumber_start')))
    .filter(ee.Filter.lt('system:time_start', latest.date().advance(-MIN_GAP_DAYS, 'day').millis()));
  var hasPrevious = previousCands.size().getInfo() > 0;

  print('LATEST scene chosen:', latest.get('system:index'), latest.get('date'));
  print('PREVIOUS scene (same pass + orbit):', hasPrevious ?
        ee.Image(previousCands.first()).get('system:index') : 'none available');

  // ---- 5. Map: satellite basemap, VV backscatter, chip and field outlines ---
  Map.setOptions('SATELLITE');
  Map.centerObject(field, 15);
  Map.addLayer(latest.select('VV').clip(region), {min: -25, max: 0}, 'VV sigma0 dB (latest)', false);
  Map.addLayer(ee.Image().paint(region, 0, 2), {palette: ['00ffff']}, 'Exported chip');
  Map.addLayer(ee.Image().paint(field, 0, 3), {palette: ['ffdd00']}, 'Field boundary');

  // ---- 6. Exports: only for a visually verified field ----------------------
  if (FIELD_VERIFIED !== true) {
    print('EXPORTS NOT CREATED: FIELD_VERIFIED is false. Check that the yellow outline lies inside ' +
          'one real field on the satellite basemap, then set FIELD_VERIFIED = true and click Run again.');
  } else {
    exportPair(latest, 'latest');
    if (hasPrevious) { exportPair(ee.Image(previousCands.first()), 'previous'); }
    print('Export tasks created: open the Tasks tab and click Run on each one.');
  }
}

// ---- Export helper: VV.tif and VH.tif on the identical grid + metadata ------
function exportPair(img, role) {
  var day = ee.Date(img.get('system:time_start')).format('YYYYMMdd').getInfo();
  ['VV', 'VH'].forEach(function (band) {
    Export.image.toDrive({
      image: img.select(band).toFloat().unmask(NODATA, false),
      description: role + '_' + band + '_' + day,
      folder: DRIVE_FOLDER,
      fileNamePrefix: role + '_' + band + '_' + day,
      region: region,
      crs: CRS,
      crsTransform: crsTransform,
      maxPixels: 1e9,
      fileFormat: 'GeoTIFF',
      formatOptions: {cloudOptimized: true, noData: NODATA}
    });
  });
  var meta = ee.Feature(null, {
    field_id: FIELD_ID,
    field_verified: FIELD_VERIFIED,
    role: role,
    product_id: img.get('system:index'),
    acquisition_start: ee.Date(img.get('system:time_start')).format("YYYY-MM-dd'T'HH:mm:ss'Z'"),
    platform: ee.String('Sentinel-1').cat(ee.String(img.get('platform_number'))),
    instrument_mode: img.get('instrumentMode'),
    polarisations: ee.List(img.get('transmitterReceiverPolarisation')).join(','),
    orbit_pass: img.get('orbitProperties_pass'),
    relative_orbit: img.get('relativeOrbitNumber_start'),
    resolution_meters: img.get('resolution_meters'),
    backscatter: 'sigma0',
    units: 'dB',
    source: 'Google Earth Engine COPERNICUS/S1_GRD',
    gee_preprocessing: 'orbit file; GRD border noise removal; thermal noise removal; radiometric ' +
                       'calibration to sigma0; terrain correction (SRTM 30 m DEM); 10*log10 dB; ' +
                       'no radiometric terrain flattening',
    speckle_filter: 'none',
    crs: CRS,
    crs_transform: crsTransform.join(','),
    nodata: NODATA
  });
  Export.table.toDrive({
    collection: ee.FeatureCollection([meta]),
    description: role + '_metadata_' + day,
    folder: DRIVE_FOLDER,
    fileNamePrefix: role + '_metadata_' + day,
    fileFormat: 'CSV'
  });
}
