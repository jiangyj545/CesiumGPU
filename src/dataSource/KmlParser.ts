import { Cartesian3 } from '../math/Cartesian3';
import { Color } from '../math/Color';
import { JulianDate } from '../math/JulianDate';
import { parseXml } from '../xml/XmlDocument';
import type { XmlElement } from '../xml/XmlDocument';
import { HeightReference } from './BillboardStyle';
import { Entity } from './Entity';
import type {
  BillboardGraphics,
  EntityOptions,
  LabelGraphics,
  PointGraphics,
  PolygonGraphics,
  PolygonHierarchy,
  PolylineGraphics,
} from './Entity';
import { EntityCollection } from './EntityCollection';
import { TimeInterval } from './TimeInterval';
import { TimeIntervalCollection } from './TimeIntervalCollection';

/**
 * KmlParser.ts - pure KML parsing (`parseKml`) and entity conversion
 * (`kmlToEntities`), built on the dependency-free {@link parseXml}. No
 * browser `DOMParser` is used, so everything here runs in node.
 *
 * Supported subset:
 * - Document / Folder / Placemark, `name`, `description`;
 * - geometries: Point, LineString, LinearRing (as polyline), Polygon
 *   (outer/inner boundary), MultiGeometry (flattened into `id#n` entities);
 * - styles: `Style` / `StyleMap` (`normal` pair) / `styleUrl "#id"` and
 *   inline `Style` (inline overrides shared): LineStyle, PolyStyle,
 *   IconStyle (`Icon/href` -> billboard), LabelStyle;
 * - `TimeStamp/when` (single instant) and `TimeSpan/begin|end` -> availability;
 * - `ExtendedData/Data` -> `entity.properties`;
 * - `altitudeMode`: `clampToGround` (default) and `absolute`;
 * - KML colours `aabbggrr`.
 *
 * Unsupported (recorded in {@link KmlModel.warnings}, never silent):
 * `gx:Track`, GroundOverlay, NetworkLink, Region/Lod, PhotoOverlay, `Model`,
 * `Schema`/`SchemaData`, `relativeToGround` refinement (warned and treated as
 * `absolute`), `PolyStyle` outline / `fill=0` (polygon drawn filled),
 * `LabelStyle` scale (when != 1).
 */

/** A KML geographic coordinate (degrees + metres). */
export interface KmlCoordinate {
  /** Longitude in degrees. */
  lon: number;
  /** Latitude in degrees. */
  lat: number;
  /** Ellipsoidal height in metres. */
  height: number;
}

/** Supported KML altitude modes (after mapping / warnings). */
export type KmlAltitudeMode = 'clampToGround' | 'absolute';

/** One parsed KML geometry (MultiGeometry is flattened into several). */
export type KmlGeometry =
  | { kind: 'point'; position: KmlCoordinate; altitudeMode: KmlAltitudeMode }
  | { kind: 'line'; coordinates: KmlCoordinate[]; altitudeMode: KmlAltitudeMode }
  | {
      kind: 'polygon';
      outer: KmlCoordinate[];
      inner: KmlCoordinate[][];
      altitudeMode: KmlAltitudeMode;
    };

/** Resolved KML style fields that map onto engine graphics. */
export interface KmlStyle {
  /** LineStyle colour (KML `aabbggrr`). */
  lineColor?: Color;
  /** LineStyle width in pixels (KML default 1). */
  lineWidth?: number;
  /** PolyStyle fill colour (KML `aabbggrr`). */
  polyColor?: Color;
  /** PolyStyle `fill` flag (KML default true; `false` is warned and still filled). */
  polyFill?: boolean;
  /** PolyStyle `outline` flag (parsed, not rendered). */
  polyOutline?: boolean;
  /** IconStyle `Icon/href` URL (present -> Point renders as a billboard). */
  iconHref?: string;
  /** IconStyle colour. */
  iconColor?: Color;
  /** IconStyle scale (KML default 1). */
  iconScale?: number;
  /** LabelStyle colour. */
  labelColor?: Color;
  /** LabelStyle scale (engine labels do not support scale; != 1 produces a warning). */
  labelScale?: number;
}

/** One parsed KML Placemark (geometries already flattened from MultiGeometry). */
export interface KmlPlacemark {
  /** XML `id` attribute of the Placemark, when present. */
  id?: string;
  /** Placemark `name`. */
  name?: string;
  /** Placemark `description` (also copied to `properties.description`). */
  description?: string;
  /** Resolved style (shared styleUrl + inline Style overrides). */
  style: KmlStyle;
  /** Flattened geometry list (non-empty; placemarks without geometry are skipped). */
  geometries: KmlGeometry[];
  /** Availability from TimeStamp / TimeSpan, when present and valid. */
  availability?: TimeIntervalCollection;
  /** `ExtendedData/Data` entries plus `description`. */
  properties?: Record<string, unknown>;
}

/** Output of {@link parseKml}. */
export interface KmlModel {
  /** Document `name`, when present. */
  name?: string;
  /** Parsed placemarks in document order. */
  placemarks: KmlPlacemark[];
  /** Warnings for skipped / unsupported / malformed members (never thrown). */
  warnings: string[];
}

/** Sentinel bounds for open-ended TimeSpan (`begin`-only / `end`-only). */
const MIN_JULIAN = new JulianDate(-100000000, 0);
/** Sentinel bounds for open-ended TimeSpan (`begin`-only / `end`-only). */
const MAX_JULIAN = new JulianDate(100000000, 0);

/** Internal traversal context shared by the recursive feature walker. */
interface ParseContext {
  warnings: string[];
  styles: Map<string, XmlElement>;
  styleMaps: Map<string, XmlElement>;
  model: KmlModel;
  placemarkIndex: number;
}

/** Tolerant metadata elements ignored at Document / Folder / Placemark level. */
const IGNORED_FEATURE_ELEMENTS = new Set([
  'open',
  'visibility',
  'Snippet',
  'snippet',
  'address',
  'phoneNumber',
]);

/** Explicitly unsupported KML feature-level elements (warned). */
const UNSUPPORTED_FEATURE_ELEMENTS = new Set([
  'GroundOverlay',
  'NetworkLink',
  'PhotoOverlay',
  'ScreenOverlay',
  'Schema',
  'Region',
  'Lod',
  'LookAt',
  'Camera',
]);

/** Trimmed direct text of the first child element named `name` (undefined when empty). */
function childText(el: XmlElement, name: string): string | undefined {
  const child = el.child(name);
  if (!child) return undefined;
  const text = child.textContent.trim();
  return text.length > 0 ? text : undefined;
}

/** Convert geographic degrees + metres to normalised ECEF keeping the height. */
function lonLatToNormalized(lon: number, lat: number, height: number): Cartesian3 {
  const dir = Cartesian3.normalize(Cartesian3.fromDegrees(lon, lat, 0), new Cartesian3());
  const scale = 1 + height / Cartesian3.EARTH_RADIUS;
  return new Cartesian3(dir.x * scale, dir.y * scale, dir.z * scale);
}

/** Parse a KML colour `aabbggrr` (8 hex digits) into a {@link Color}. */
function parseKmlColor(text: string, warnings: string[], label: string): Color | undefined {
  const hex = text.trim().replace(/^#/, '');
  if (!/^[0-9a-fA-F]{8}$/.test(hex)) {
    warnings.push(`${label}: invalid KML colour '${text}' (expected aabbggrr), ignored`);
    return undefined;
  }
  const aa = parseInt(hex.slice(0, 2), 16);
  const bb = parseInt(hex.slice(2, 4), 16);
  const gg = parseInt(hex.slice(4, 6), 16);
  const rr = parseInt(hex.slice(6, 8), 16);
  return new Color(rr / 255, gg / 255, bb / 255, aa / 255);
}

/** Parse a KML boolean (`1`/`0`/`true`/`false`). */
function parseKmlBoolean(text: string): boolean | undefined {
  const value = text.trim().toLowerCase();
  if (value === '1' || value === 'true') return true;
  if (value === '0' || value === 'false') return false;
  return undefined;
}

/** Parse an ISO 8601 string into a {@link JulianDate}; warns when invalid. */
function parseKmlIso(text: string, warnings: string[], label: string): JulianDate | undefined {
  try {
    return JulianDate.fromIso8601(text);
  } catch (error) {
    warnings.push(`${label}: invalid ISO 8601 '${text}' (${error instanceof Error ? error.message : String(error)}), ignored`);
    return undefined;
  }
}

/** Parse a KML `coordinates` text: whitespace-separated `lon,lat[,alt]` tuples. */
function parseCoordinates(
  text: string,
  warnings: string[],
  label: string
): KmlCoordinate[] | undefined {
  // KML allows whitespace around the commas ("116.39, 39.9, 0"): collapse it
  // before splitting on whitespace so a tuple with spaces stays one tuple.
  const normalized = text.trim().replace(/\s*,\s*/g, ',');
  const tuples = normalized.split(/\s+/).filter((t) => t.length > 0);
  if (tuples.length === 0) {
    warnings.push(`${label}: empty coordinates, ignored`);
    return undefined;
  }
  const out: KmlCoordinate[] = [];
  for (const tuple of tuples) {
    const parts = tuple.split(',');
    const lon = Number(parts[0]);
    const lat = Number(parts[1]);
    const heightText = parts.length > 2 ? parts[2].trim() : '';
    const height = heightText === '' ? 0 : Number(heightText);
    if (parts.length > 3) {
      warnings.push(`${label}: coordinate tuple '${tuple}' has ${parts.length} components, extra ignored`);
    }
    if (parts.length < 2 || !Number.isFinite(lon) || !Number.isFinite(lat) || !Number.isFinite(height)) {
      warnings.push(`${label}: invalid coordinate tuple '${tuple}', skipped`);
      continue;
    }
    out.push({ lon, lat, height });
  }
  return out.length > 0 ? out : undefined;
}

/** Append a closing copy of the first coordinate when the ring is not explicitly closed. */
function closeRing(coords: KmlCoordinate[]): KmlCoordinate[] {
  if (coords.length < 2) return coords;
  const first = coords[0];
  const last = coords[coords.length - 1];
  if (first.lon === last.lon && first.lat === last.lat && first.height === last.height) {
    return coords;
  }
  return [...coords, { lon: first.lon, lat: first.lat, height: first.height }];
}

/** Parse an altitudeMode element text into a supported mode (warns on refinements). */
function mapAltitudeModeText(
  text: string,
  warnings: string[],
  label: string
): KmlAltitudeMode {
  const value = text.trim();
  switch (value) {
    case 'clampToGround':
      return 'clampToGround';
    case 'absolute':
      return 'absolute';
    case 'relativeToGround':
      warnings.push(`${label}: altitudeMode 'relativeToGround' refinement is unsupported, treated as 'absolute'`);
      return 'absolute';
    case 'clampToSeaFloor':
      warnings.push(`${label}: altitudeMode 'clampToSeaFloor' is unsupported, treated as 'clampToGround'`);
      return 'clampToGround';
    case 'relativeToSeaFloor':
      warnings.push(`${label}: altitudeMode 'relativeToSeaFloor' is unsupported, treated as 'absolute'`);
      return 'absolute';
    default:
      warnings.push(`${label}: unsupported altitudeMode '${value}', treated as 'clampToGround'`);
      return 'clampToGround';
  }
}

/** Read the altitudeMode of a geometry element (fallback = Placemark-level or clampToGround). */
function parseAltitudeMode(
  geometry: XmlElement,
  fallback: KmlAltitudeMode,
  warnings: string[],
  label: string
): KmlAltitudeMode {
  const el = geometry.child('altitudeMode');
  if (!el) return fallback;
  const text = el.textContent.trim();
  if (text.length === 0) return fallback;
  return mapAltitudeModeText(text, warnings, `${label}.altitudeMode`);
}

/** Parse a `<Point>` geometry. */
function parsePointGeometry(
  el: XmlElement,
  fallback: KmlAltitudeMode,
  warnings: string[],
  label: string
): KmlGeometry | undefined {
  const coordsEl = el.child('coordinates');
  if (!coordsEl) {
    warnings.push(`${label}: Point has no <coordinates>, skipped`);
    return undefined;
  }
  const coords = parseCoordinates(coordsEl.textContent, warnings, `${label}.coordinates`);
  if (!coords || coords.length === 0) return undefined;
  if (coords.length > 1) {
    warnings.push(`${label}: Point has ${coords.length} coordinates, only the first is used`);
  }
  const altitudeMode = parseAltitudeMode(el, fallback, warnings, label);
  return { kind: 'point', position: coords[0], altitudeMode };
}

/** Parse a `<LineString>` / `<LinearRing>` geometry as a polyline. */
function parseLineGeometry(
  el: XmlElement,
  kind: 'LineString' | 'LinearRing',
  fallback: KmlAltitudeMode,
  warnings: string[],
  label: string
): KmlGeometry | undefined {
  const coordsEl = el.child('coordinates');
  if (!coordsEl) {
    warnings.push(`${label}: ${kind} has no <coordinates>, skipped`);
    return undefined;
  }
  const parsed = parseCoordinates(coordsEl.textContent, warnings, `${label}.coordinates`);
  if (!parsed) return undefined;
  const coordinates = kind === 'LinearRing' ? closeRing(parsed) : parsed;
  if (coordinates.length < 2) {
    warnings.push(`${label}: ${kind} needs at least 2 coordinates, skipped`);
    return undefined;
  }
  const altitudeMode = parseAltitudeMode(el, fallback, warnings, label);
  return { kind: 'line', coordinates, altitudeMode };
}

/** Parse a `<Polygon>` geometry (outer + inner boundaries). */
function parsePolygonGeometry(
  el: XmlElement,
  fallback: KmlAltitudeMode,
  warnings: string[],
  label: string
): KmlGeometry | undefined {
  const outerBoundary = el.child('outerBoundaryIs');
  const outerRing = outerBoundary?.child('LinearRing');
  const outerCoordsEl = outerRing?.child('coordinates');
  if (!outerCoordsEl) {
    warnings.push(`${label}: Polygon has no outerBoundaryIs/LinearRing/coordinates, skipped`);
    return undefined;
  }
  const outerRaw = parseCoordinates(outerCoordsEl.textContent, warnings, `${label}.outerBoundaryIs`);
  if (!outerRaw || outerRaw.length < 3) {
    if (outerRaw) warnings.push(`${label}: Polygon outer ring needs at least 3 coordinates, skipped`);
    return undefined;
  }
  const outer = closeRing(outerRaw);
  const inner: KmlCoordinate[][] = [];
  el.childrenNamed('innerBoundaryIs').forEach((innerEl, index) => {
    const innerCoordsEl = innerEl.child('LinearRing')?.child('coordinates');
    if (!innerCoordsEl) {
      warnings.push(`${label}.innerBoundaryIs[${index}]: missing LinearRing/coordinates, skipped`);
      return;
    }
    const ring = parseCoordinates(innerCoordsEl.textContent, warnings, `${label}.innerBoundaryIs[${index}]`);
    if (!ring || ring.length < 3) {
      if (ring) warnings.push(`${label}.innerBoundaryIs[${index}]: needs at least 3 coordinates, skipped`);
      return;
    }
    inner.push(closeRing(ring));
  });
  const altitudeMode = parseAltitudeMode(el, fallback, warnings, label);
  return { kind: 'polygon', outer, inner, altitudeMode };
}

/** Parse one geometry child element into zero or more flattened geometries. */
function parseGeometryElement(
  el: XmlElement,
  fallback: KmlAltitudeMode,
  warnings: string[],
  label: string
): KmlGeometry[] {
  switch (el.name) {
    case 'Point': {
      const g = parsePointGeometry(el, fallback, warnings, label);
      return g ? [g] : [];
    }
    case 'LineString': {
      const g = parseLineGeometry(el, 'LineString', fallback, warnings, label);
      return g ? [g] : [];
    }
    case 'LinearRing': {
      const g = parseLineGeometry(el, 'LinearRing', fallback, warnings, label);
      return g ? [g] : [];
    }
    case 'Polygon': {
      const g = parsePolygonGeometry(el, fallback, warnings, label);
      return g ? [g] : [];
    }
    case 'MultiGeometry': {
      const out: KmlGeometry[] = [];
      for (const child of el.children) {
        if (
          child.name === 'Point' ||
          child.name === 'LineString' ||
          child.name === 'LinearRing' ||
          child.name === 'Polygon' ||
          child.name === 'MultiGeometry'
        ) {
          out.push(...parseGeometryElement(child, fallback, warnings, `${label}.${child.name}`));
        } else if (child.name === 'Model' || child.name === 'Track' || child.name === 'MultiTrack') {
          warnings.push(`${label}: unsupported KML geometry '${child.name}', ignored`);
        } else if (child.name === 'altitudeMode') {
          // handled by each child geometry; MultiGeometry-level mode is non-standard.
          warnings.push(`${label}.MultiGeometry: altitudeMode on MultiGeometry is ignored`);
        } else {
          warnings.push(`${label}: unsupported KML element '${child.name}', ignored`);
        }
      }
      return out;
    }
    case 'Model':
    case 'Track':
    case 'MultiTrack':
      warnings.push(`${label}: unsupported KML geometry '${el.name}', ignored`);
      return [];
    default:
      warnings.push(`${label}: unsupported KML geometry '${el.name}', ignored`);
      return [];
  }
}

/** Apply all fields of a `<Style>` element onto `target` (fields present override). */
function applyStyleElement(
  styleEl: XmlElement,
  target: KmlStyle,
  warnings: string[],
  label: string
): void {
  for (const child of styleEl.children) {
    switch (child.name) {
      case 'LineStyle': {
        const colorText = child.child('color')?.textContent.trim();
        if (colorText !== undefined) {
          const color = parseKmlColor(colorText, warnings, `${label}.LineStyle.color`);
          if (color) target.lineColor = color;
        }
        const widthText = child.child('width')?.textContent.trim();
        if (widthText !== undefined) {
          const width = Number(widthText);
          if (Number.isFinite(width) && width >= 0) target.lineWidth = width;
          else warnings.push(`${label}.LineStyle.width: invalid number '${widthText}', ignored`);
        }
        for (const sub of child.children) {
          if (sub.name !== 'color' && sub.name !== 'width') {
            warnings.push(`${label}.LineStyle: unsupported KML element '${sub.name}', ignored`);
          }
        }
        break;
      }
      case 'PolyStyle': {
        const colorText = child.child('color')?.textContent.trim();
        if (colorText !== undefined) {
          const color = parseKmlColor(colorText, warnings, `${label}.PolyStyle.color`);
          if (color) target.polyColor = color;
        }
        const fillText = child.child('fill')?.textContent.trim();
        if (fillText !== undefined) {
          const fill = parseKmlBoolean(fillText);
          if (fill !== undefined) target.polyFill = fill;
          else warnings.push(`${label}.PolyStyle.fill: invalid boolean '${fillText}', ignored`);
        }
        const outlineText = child.child('outline')?.textContent.trim();
        if (outlineText !== undefined) {
          const outline = parseKmlBoolean(outlineText);
          if (outline !== undefined) target.polyOutline = outline;
          else warnings.push(`${label}.PolyStyle.outline: invalid boolean '${outlineText}', ignored`);
        }
        for (const sub of child.children) {
          if (sub.name !== 'color' && sub.name !== 'fill' && sub.name !== 'outline') {
            warnings.push(`${label}.PolyStyle: unsupported KML element '${sub.name}', ignored`);
          }
        }
        break;
      }
      case 'IconStyle': {
        const colorText = child.child('color')?.textContent.trim();
        if (colorText !== undefined) {
          const color = parseKmlColor(colorText, warnings, `${label}.IconStyle.color`);
          if (color) target.iconColor = color;
        }
        const scaleText = child.child('scale')?.textContent.trim();
        if (scaleText !== undefined) {
          const scale = Number(scaleText);
          if (Number.isFinite(scale) && scale >= 0) target.iconScale = scale;
          else warnings.push(`${label}.IconStyle.scale: invalid number '${scaleText}', ignored`);
        }
        const iconEl = child.child('Icon');
        if (iconEl) {
          const href = iconEl.child('href')?.textContent.trim();
          if (href !== undefined && href.length > 0) target.iconHref = href;
          for (const sub of iconEl.children) {
            if (sub.name !== 'href') {
              warnings.push(`${label}.IconStyle.Icon: unsupported KML element '${sub.name}', ignored`);
            }
          }
        }
        for (const sub of child.children) {
          if (sub.name !== 'color' && sub.name !== 'scale' && sub.name !== 'Icon') {
            warnings.push(`${label}.IconStyle: unsupported KML element '${sub.name}', ignored`);
          }
        }
        break;
      }
      case 'LabelStyle': {
        const colorText = child.child('color')?.textContent.trim();
        if (colorText !== undefined) {
          const color = parseKmlColor(colorText, warnings, `${label}.LabelStyle.color`);
          if (color) target.labelColor = color;
        }
        const scaleText = child.child('scale')?.textContent.trim();
        if (scaleText !== undefined) {
          const scale = Number(scaleText);
          if (Number.isFinite(scale) && scale >= 0) target.labelScale = scale;
          else warnings.push(`${label}.LabelStyle.scale: invalid number '${scaleText}', ignored`);
        }
        for (const sub of child.children) {
          if (sub.name !== 'color' && sub.name !== 'scale') {
            warnings.push(`${label}.LabelStyle: unsupported KML element '${sub.name}', ignored`);
          }
        }
        break;
      }
      case 'BalloonStyle':
      case 'ListStyle':
        warnings.push(`${label}: unsupported KML style element '${child.name}', ignored`);
        break;
      default:
        warnings.push(`${label}: unsupported KML style element '${child.name}', ignored`);
        break;
    }
  }
}

/** Extract the `#id` fragment from a `styleUrl` value (local refs and `file.kml#id`). */
function styleUrlFragment(url: string): string | undefined {
  const hash = url.lastIndexOf('#');
  if (hash < 0) return undefined;
  const id = url.slice(hash + 1).trim();
  return id.length > 0 ? id : undefined;
}

/** Resolve a `styleUrl` reference (Style or StyleMap `normal` pair) onto `target`. */
function resolveStyleUrl(
  url: string,
  styles: Map<string, XmlElement>,
  styleMaps: Map<string, XmlElement>,
  target: KmlStyle,
  warnings: string[],
  label: string,
  visited: Set<string>
): void {
  const trimmed = url.trim();
  if (trimmed.length === 0) {
    warnings.push(`${label}: empty styleUrl, ignored`);
    return;
  }
  const id = styleUrlFragment(trimmed);
  if (id === undefined) {
    warnings.push(`${label}: unsupported styleUrl '${trimmed}' (no '#id' fragment), ignored`);
    return;
  }
  if (visited.has(id)) {
    warnings.push(`${label}: cyclic styleUrl '#${id}', ignored`);
    return;
  }
  visited.add(id);
  const styleEl = styles.get(id);
  if (styleEl) {
    applyStyleElement(styleEl, target, warnings, `${label} '#${id}'`);
    return;
  }
  const mapEl = styleMaps.get(id);
  if (mapEl) {
    const pairs = mapEl.childrenNamed('Pair');
    const normalPair =
      pairs.find((pair) => (pair.child('key')?.textContent.trim() ?? '') === 'normal') ?? pairs[0];
    if (!normalPair) {
      warnings.push(`${label}: StyleMap '#${id}' has no <Pair>, ignored`);
      return;
    }
    const innerUrl = normalPair.child('styleUrl')?.textContent.trim();
    const innerStyle = normalPair.child('Style');
    if (innerUrl && innerUrl.length > 0) {
      resolveStyleUrl(innerUrl, styles, styleMaps, target, warnings, label, visited);
    }
    if (innerStyle) {
      applyStyleElement(innerStyle, target, warnings, `${label} '#${id}'`);
    }
    return;
  }
  warnings.push(`${label}: unknown styleUrl '#${id}', ignored`);
}

/** Resolve a Placemark's style: `styleUrl` (unless overridden by inline Style). */
function resolvePlacemarkStyle(
  placemark: XmlElement,
  styles: Map<string, XmlElement>,
  styleMaps: Map<string, XmlElement>,
  warnings: string[],
  label: string
): KmlStyle {
  const target: KmlStyle = {};
  const styleUrl = placemark.child('styleUrl');
  if (styleUrl) {
    resolveStyleUrl(
      styleUrl.textContent,
      styles,
      styleMaps,
      target,
      warnings,
      `${label}.styleUrl`,
      new Set<string>()
    );
  }
  for (const inline of placemark.childrenNamed('Style')) {
    applyStyleElement(inline, target, warnings, `${label}.Style`);
  }
  return target;
}

/** Parse TimeStamp / TimeSpan into a {@link TimeIntervalCollection}. */
function parsePlacemarkTime(
  placemark: XmlElement,
  warnings: string[],
  label: string
): TimeIntervalCollection | undefined {
  const timeStamp = placemark.child('TimeStamp');
  const timeSpan = placemark.child('TimeSpan');
  if (timeStamp && timeSpan) {
    warnings.push(`${label}: both TimeStamp and TimeSpan present, using TimeStamp`);
  }
  if (timeStamp) {
    const whenText = childText(timeStamp, 'when');
    if (whenText === undefined) {
      warnings.push(`${label}.TimeStamp: missing <when>, ignored`);
      return undefined;
    }
    const when = parseKmlIso(whenText, warnings, `${label}.TimeStamp.when`);
    if (!when) return undefined;
    const collection = new TimeIntervalCollection();
    collection.addInterval(
      new TimeInterval({ start: when, stop: when, isStartIncluded: true, isStopIncluded: true })
    );
    return collection;
  }
  if (timeSpan) {
    const beginText = childText(timeSpan, 'begin');
    const endText = childText(timeSpan, 'end');
    if (beginText === undefined && endText === undefined) {
      warnings.push(`${label}.TimeSpan: missing both <begin> and <end>, ignored`);
      return undefined;
    }
    const begin = beginText !== undefined ? parseKmlIso(beginText, warnings, `${label}.TimeSpan.begin`) : undefined;
    const end = endText !== undefined ? parseKmlIso(endText, warnings, `${label}.TimeSpan.end`) : undefined;
    if (beginText !== undefined && !begin) return undefined;
    if (endText !== undefined && !end) return undefined;
    const start = begin ?? MIN_JULIAN;
    const stop = end ?? MAX_JULIAN;
    if (JulianDate.compare(start, stop) > 0) {
      warnings.push(`${label}.TimeSpan: begin is after end, interval will be empty`);
    }
    const collection = new TimeIntervalCollection();
    collection.addInterval(new TimeInterval({ start, stop }));
    return collection;
  }
  return undefined;
}

/** Parse `ExtendedData/Data` entries into a properties bag. */
function parseExtendedData(
  extendedData: XmlElement,
  properties: Record<string, unknown>,
  warnings: string[],
  label: string
): void {
  for (const child of extendedData.children) {
    if (child.name === 'Data') {
      const name = child.attr('name')?.trim();
      if (name === undefined || name.length === 0) {
        warnings.push(`${label}.ExtendedData.Data: missing 'name' attribute, ignored`);
        continue;
      }
      const valueEl = child.child('value');
      const value = valueEl ? valueEl.textContent.trim() : child.textContent.trim();
      properties[name] = value;
    } else if (child.name === 'SchemaData') {
      warnings.push(`${label}: unsupported KML element 'SchemaData', ignored`);
    } else {
      warnings.push(`${label}.ExtendedData: unsupported KML element '${child.name}', ignored`);
    }
  }
}

/** Parse a `<Placemark>` into a model entry (undefined when it yields no geometry). */
function parsePlacemark(
  el: XmlElement,
  ctx: ParseContext,
  index: number
): KmlPlacemark | undefined {
  const idAttr = el.attr('id')?.trim();
  const id = idAttr !== undefined && idAttr.length > 0 ? idAttr : undefined;
  const name = childText(el, 'name');
  const description = childText(el, 'description');
  const label = `placemark ${id ?? (name ? `'${name}'` : `#${index}`)}`;

  const style = resolvePlacemarkStyle(el, ctx.styles, ctx.styleMaps, ctx.warnings, label);
  const availability = parsePlacemarkTime(el, ctx.warnings, label);

  const properties: Record<string, unknown> = {};
  if (description !== undefined) properties.description = description;
  const extendedData = el.child('ExtendedData');
  if (extendedData) parseExtendedData(extendedData, properties, ctx.warnings, label);

  let fallbackAltitudeMode: KmlAltitudeMode = 'clampToGround';
  const placemarkAltitude = el.child('altitudeMode');
  if (placemarkAltitude) {
    const text = placemarkAltitude.textContent.trim();
    if (text.length > 0) {
      fallbackAltitudeMode = mapAltitudeModeText(text, ctx.warnings, `${label}.altitudeMode`);
    }
  }

  const geometries: KmlGeometry[] = [];
  for (const child of el.children) {
    switch (child.name) {
      case 'Point':
      case 'LineString':
      case 'LinearRing':
      case 'Polygon':
      case 'MultiGeometry':
        geometries.push(
          ...parseGeometryElement(child, fallbackAltitudeMode, ctx.warnings, `${label}.${child.name}`)
        );
        break;
      case 'name':
      case 'description':
      case 'styleUrl':
      case 'Style':
      case 'TimeStamp':
      case 'TimeSpan':
      case 'ExtendedData':
      case 'altitudeMode':
        break;
      case 'Model':
      case 'Track':
      case 'MultiTrack':
        ctx.warnings.push(`${label}: unsupported KML geometry '${child.name}', ignored`);
        break;
      default:
        if (IGNORED_FEATURE_ELEMENTS.has(child.name)) break;
        if (UNSUPPORTED_FEATURE_ELEMENTS.has(child.name)) {
          ctx.warnings.push(`${label}: unsupported KML element '${child.name}', ignored`);
          break;
        }
        ctx.warnings.push(`${label}: unsupported KML element '${child.name}', ignored`);
        break;
    }
  }

  if (geometries.length === 0) {
    ctx.warnings.push(`${label}: no supported geometry, placemark skipped`);
    return undefined;
  }
  const placemark: KmlPlacemark = { style, geometries };
  if (id !== undefined) placemark.id = id;
  if (name !== undefined) placemark.name = name;
  if (description !== undefined) placemark.description = description;
  if (availability) placemark.availability = availability;
  if (Object.keys(properties).length > 0) placemark.properties = properties;
  return placemark;
}

/** Recursively walk a Document / Folder / root `<kml>` element. */
function visitContainer(
  el: XmlElement,
  ctx: ParseContext,
  kind: 'kml' | 'Document' | 'Folder'
): void {
  for (const child of el.children) {
    switch (child.name) {
      case 'Document': {
        const docName = childText(child, 'name');
        if (ctx.model.name === undefined && docName !== undefined) ctx.model.name = docName;
        visitContainer(child, ctx, 'Document');
        break;
      }
      case 'Folder':
        visitContainer(child, ctx, 'Folder');
        break;
      case 'Placemark': {
        const index = ctx.placemarkIndex;
        ctx.placemarkIndex += 1;
        const placemark = parsePlacemark(child, ctx, index);
        if (placemark) ctx.model.placemarks.push(placemark);
        break;
      }
      case 'name': {
        if (kind !== 'Folder') {
          const text = child.textContent.trim();
          if (ctx.model.name === undefined && text.length > 0) ctx.model.name = text;
        }
        break;
      }
      case 'description':
      case 'Style':
      case 'StyleMap':
        break;
      default:
        if (IGNORED_FEATURE_ELEMENTS.has(child.name)) break;
        if (UNSUPPORTED_FEATURE_ELEMENTS.has(child.name)) {
          ctx.warnings.push(`unsupported KML element '${child.name}', ignored`);
          break;
        }
        ctx.warnings.push(`unsupported KML element '${child.name}', ignored`);
        break;
    }
  }
}

/** Collect every `<Style id>` and `<StyleMap id>` in the document into lookup maps. */
function collectStyles(root: XmlElement, ctx: ParseContext): void {
  const visit = (el: XmlElement): void => {
    for (const child of el.children) {
      if (child.name === 'Style') {
        const id = child.attr('id')?.trim();
        if (id !== undefined && id.length > 0) ctx.styles.set(id, child);
      } else if (child.name === 'StyleMap') {
        const id = child.attr('id')?.trim();
        if (id !== undefined && id.length > 0) ctx.styleMaps.set(id, child);
      }
      visit(child);
    }
  };
  visit(root);
}

/**
 * Parse KML XML text into a {@link KmlModel} (pure; no DOM / DOMParser).
 *
 * @param xml - KML source text.
 * @returns the parsed document name, placemarks and warnings.
 * @throws when the XML is malformed (`parseXml` error with line/column) or
 *   the root element is not `<kml>`.
 */
export function parseKml(xml: string): KmlModel {
  const root = parseXml(xml);
  if (root.name !== 'kml') {
    throw new Error(`KmlParser: expected <kml> root element, got <${root.name}>`);
  }
  const model: KmlModel = { placemarks: [], warnings: [] };
  const ctx: ParseContext = {
    warnings: model.warnings,
    styles: new Map<string, XmlElement>(),
    styleMaps: new Map<string, XmlElement>(),
    model,
    placemarkIndex: 0,
  };
  collectStyles(root, ctx);
  visitContainer(root, ctx, 'kml');
  return model;
}

/** Convert a KML coordinate to normalised ECEF according to the altitude mode. */
function coordToNormalized(coord: KmlCoordinate, mode: KmlAltitudeMode): Cartesian3 {
  return lonLatToNormalized(coord.lon, coord.lat, mode === 'absolute' ? coord.height : 0);
}

/** Pick a unique base entity id (warns and suffixes when the collection already has it). */
function reserveBaseId(
  baseId: string,
  total: number,
  entities: EntityCollection,
  warnings: string[]
): string {
  const idOf = (base: string): string => (total > 1 ? `${base}#0` : base);
  if (entities.getById(idOf(baseId)) === undefined) return baseId;
  let suffix = 1;
  let fallback = `${baseId}-${suffix}`;
  while (entities.getById(idOf(fallback)) !== undefined) fallback = `${baseId}-${++suffix}`;
  warnings.push(`duplicate KML placemark id '${baseId}', using '${fallback}'`);
  return fallback;
}

/** Build the point-derived graphics (billboard or point + label) for a Point geometry. */
function applyPointGraphics(
  options: EntityOptions,
  style: KmlStyle,
  placemarkName: string | undefined,
  warnings: string[],
  label: string
): void {
  if (style.iconHref !== undefined) {
    const billboard: BillboardGraphics = { image: style.iconHref };
    if (style.iconScale !== undefined) billboard.scale = style.iconScale;
    if (style.iconColor !== undefined) billboard.color = style.iconColor.clone();
    options.billboard = billboard;
  } else {
    const point: PointGraphics = {
      color: (style.iconColor ?? Color.WHITE).clone(),
      pixelSize: 8,
    };
    options.point = point;
  }
  if (placemarkName !== undefined && placemarkName.length > 0) {
    const labelGraphics: LabelGraphics = { text: placemarkName, font: '16px sans-serif' };
    if (style.labelColor !== undefined) labelGraphics.fillColor = style.labelColor.clone();
    if (style.labelScale !== undefined && style.labelScale !== 1) {
      warnings.push(`${label}: LabelStyle scale ${style.labelScale} is unsupported by engine labels, ignored`);
    }
    options.label = labelGraphics;
  }
}

/** Convert a parsed {@link KmlModel} into entities (MultiGeometry already flattened). */
export function kmlToEntities(model: KmlModel, entities: EntityCollection): string[] {
  const warnings: string[] = [];
  model.placemarks.forEach((placemark, index) => {
    const baseRaw = placemark.id ?? `kml-placemark-${index}`;
    const baseId = reserveBaseId(baseRaw, placemark.geometries.length, entities, warnings);
    const total = placemark.geometries.length;
    placemark.geometries.forEach((geometry, geomIndex) => {
      const id = total > 1 ? `${baseId}#${geomIndex}` : baseId;
      const label = total > 1 ? `placemark '${baseId}'#${geomIndex}` : `placemark '${baseId}'`;
      const options: EntityOptions = { id };
      if (placemark.name !== undefined) options.name = placemark.name;
      if (placemark.availability !== undefined) {
        options.availability = placemark.availability.clone();
      }
      if (placemark.properties !== undefined) {
        options.properties = { ...placemark.properties };
      }
      if (geometry.kind === 'point') {
        const height = geometry.altitudeMode === 'absolute' ? geometry.position.height : 0;
        options.position = lonLatToNormalized(geometry.position.lon, geometry.position.lat, height);
        if (geometry.altitudeMode === 'clampToGround') {
          options.heightReference = HeightReference.CLAMP_TO_GROUND;
        }
        applyPointGraphics(options, placemark.style, placemark.name, warnings, label);
      } else if (geometry.kind === 'line') {
        const polyline: PolylineGraphics = {
          positions: geometry.coordinates.map((c) => coordToNormalized(c, geometry.altitudeMode)),
          width: placemark.style.lineWidth ?? 1,
          color: (placemark.style.lineColor ?? Color.WHITE).clone(),
        };
        if (geometry.altitudeMode === 'clampToGround') {
          polyline.heightReference = 'clampToGround';
        }
        options.polyline = polyline;
      } else {
        const hierarchy: PolygonHierarchy = {
          positions: geometry.outer.map((c) => coordToNormalized(c, geometry.altitudeMode)),
        };
        if (geometry.inner.length > 0) {
          hierarchy.holes = geometry.inner.map((ring) =>
            ring.map((c) => coordToNormalized(c, geometry.altitudeMode))
          );
        }
        const polygon: PolygonGraphics = {
          hierarchy,
          color: (placemark.style.polyColor ?? Color.WHITE).clone(),
        };
        if (geometry.altitudeMode === 'clampToGround') {
          polygon.heightReference = 'clampToGround';
        } else {
          polygon.perPositionHeight = true;
        }
        if (placemark.style.polyFill === false) {
          warnings.push(`${label}: PolyStyle fill=0 (outline-only polygon) is unsupported, polygon drawn filled`);
        }
        options.polygon = polygon;
      }
      entities.add(new Entity(options));
    });
  });
  return warnings;
}
